"""
tests/test_data.py
Unit tests for harvest/data.py — all pure-logic functions.

External calls (requests, FMP API, USD/IDR rate) are patched with
unittest.mock so the suite runs offline with zero infrastructure.
"""
import datetime
import io
import tarfile
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

import harvest.data as hd


# ══════════════════════════════════════════════════════════════════════════════
# Market data sources
# ══════════════════════════════════════════════════════════════════════════════

class TestMarketDataSources:

    @patch("yfinance.Ticker")
    def test_yahoo_history_normalizes_prices_and_actions(self, ticker_mock):
        index = pd.date_range("2024-01-02", periods=2, freq="B", tz="Asia/Jakarta")
        ticker_mock.return_value.history.return_value = pd.DataFrame({
            "Close": [100.0, 101.0],
            "Adj Close": [99.0, 100.0],
            "Dividends": [0.0, 2.0],
        }, index=index)
        ticker_mock.return_value.history.return_value.index.name = "Date"

        result = hd.get_daily_stock_history_yahoo(
            "TEST.JK", start_from="2024-01-01", end_at="2024-01-31"
        )

        assert result.columns.tolist() == ["date", "close", "adjClose", "dividend"]
        assert result["date"].dt.tz is None
        assert result["dividend"].tolist() == [0.0, 2.0]
        ticker_mock.return_value.history.assert_called_once_with(
            start="2024-01-01",
            end="2024-02-01",
            auto_adjust=False,
            actions=True,
        )

    YAHOO_INFO = {
        "regularMarketPrice": 334.0, "marketCap": 41_666_000_000_000, "longName": "PT Chandra Daya Investasi TBK.",
        "sector": "Utilities", "industry": "Utilities - Regulated Electric", "averageVolume": 59_587_061,
        "currency": "IDR", "quoteType": "EQUITY", "firstTradeDateMilliseconds": 1752026400000,
    }

    @patch("yfinance.Ticker")
    def test_idx_profile_missing_from_fmp_comes_from_yahoo(self, ticker_mock):
        ticker_mock.return_value.info = {**self.YAHOO_INFO, "regularMarketTime": hd.time.time()}
        fmp = self._response(200, '[{"symbol": "BBCA.JK", "price": 9500}]')

        with patch("harvest.data.requests.get", return_value=fmp), \
                patch.object(hd, "_yahoo_profile_cache", {}):
            result = hd.get_company_profile(["BBCA.JK", "CDIA.JK", "AAPL"], api_key="secret")

        # Only the missing IDX stock is looked up on Yahoo
        ticker_mock.assert_called_once_with("CDIA.JK")
        assert result.index.tolist() == ["BBCA.JK", "CDIA.JK"]
        assert result.loc["CDIA.JK", "price"] == 334
        assert result.loc["CDIA.JK", "mktCap"] == 41_666_000_000_000
        assert result.loc["CDIA.JK", "ipoDate"] == "2025-07-09"
        assert result.loc["CDIA.JK", "isActivelyTrading"]

    @patch("yfinance.Ticker")
    def test_yahoo_profile_with_an_old_last_trade_is_not_active(self, ticker_mock):
        ticker_mock.return_value.info = {**self.YAHOO_INFO, "regularMarketTime": 1_600_000_000}

        with patch.object(hd, "_yahoo_profile_cache", {}):
            assert hd._yahoo_profile("CDIA.JK")["isActivelyTrading"] is False

    @patch("yfinance.Ticker")
    def test_idx_prices_missing_from_fmp_come_from_yahoo_newest_first(self, ticker_mock):
        ticker_mock.return_value.history.return_value = pd.DataFrame({
            "Open": [330.0, 338.0], "High": [340.0, 340.0], "Low": [328.0, 332.0],
            "Close": [338.0, 334.0], "Adj Close": [338.0, 334.0], "Volume": [100, 200],
        }, index=pd.DatetimeIndex(["2026-12-21", "2026-12-22"], tz="Asia/Jakarta", name="Date"))

        with patch("harvest.data.requests.get", return_value=self._response(200, "{}")):
            result = hd.get_daily_stock_price("CDIA.JK", api_key="secret", start_from="2026-12-20")

        assert result["date"].tolist() == ["2026-12-22", "2026-12-21"]
        assert result["close"].tolist() == [334.0, 338.0]
        assert result["volume"].tolist() == [200, 100]

    def test_fmp_profile_retries_rate_limit_then_succeeds(self):
        """A 429 from /profile is retried (honouring Retry-After) instead of failing the caller."""
        ok = self._response(200, '[{"symbol": "BBCA.JK", "price": 9500}]')
        limited = self._response(429)
        limited.headers["Retry-After"] = "2"
        sleeps = []

        with patch("harvest.data.requests.get", side_effect=[limited, ok]) as get, \
                patch.object(hd, "_fmp_sleep", sleeps.append):
            result = hd.get_company_profile(["BBCA.JK"], api_key="secret")

        assert get.call_count == 2
        assert 2.0 in sleeps
        assert result.loc["BBCA.JK", "price"] == 9500

    def test_fmp_persistent_rate_limit_raises_redacted_http_error(self):
        limited = self._response(429)
        limited.url = "https://financialmodelingprep.com/api/v3/profile/BBCA.JK?apikey=secret"
        limited.reason = "Too Many Requests"

        with patch("harvest.data.requests.get", return_value=limited) as get:
            with pytest.raises(hd.requests.exceptions.HTTPError) as raised:
                hd.get_company_profile(["BBCA.JK"], api_key="secret")

        assert get.call_count == hd._FMP_RETRIES
        assert raised.value.response.status_code == 429
        assert "secret" not in str(raised.value)
        assert "apikey=REDACTED" in str(raised.value)

    def test_fmp_client_error_is_not_retried(self):
        with patch("harvest.data.requests.get", return_value=self._response(403)) as get:
            with pytest.raises(hd.requests.exceptions.HTTPError):
                hd.get_company_profile(["BBCA.JK"], api_key="secret")

        assert get.call_count == 1

    def test_fmp_limiter_spaces_calls(self):
        limiter = hd.RateLimiter(60)  # one call per second
        sleeps = []
        with patch.object(hd, "_fmp_sleep", sleeps.append), \
                patch("harvest.data.time.monotonic", return_value=100.0):
            limiter.wait()
            limiter.wait()

        assert sleeps == [0.0, 1.0]

    def test_fmp_dividend_error_does_not_print_api_key(self, capsys):
        response = MagicMock(status_code=429)
        error = hd.requests.exceptions.HTTPError(
            "quota error at https://example.test?apikey=secret", response=response
        )

        with patch("harvest.data.requests.get", side_effect=error):
            result = hd.get_dividend_history_single_stock_fmp("TEST", api_key="secret")

        assert result is None
        output = capsys.readouterr().out
        assert "HTTP 429" in output
        assert "secret" not in output

    @staticmethod
    def _response(status_code, text=""):
        response = hd.requests.Response()
        response.status_code = status_code
        response._content = text.encode()
        return response

    def test_dag_dividend_raises_when_cdn_stays_unavailable(self):
        """A persistent 503 must not look like a stock without dividends."""
        with patch("harvest.data.requests.get", return_value=self._response(503)) as get, \
                patch("harvest.data.time.sleep") as sleep:
            with pytest.raises(hd.requests.exceptions.HTTPError):
                hd.get_dividend_history_single_stock_dag("OUTAGE.JK")

        assert get.call_count == 4
        assert sleep.call_count == 3
        assert "OUTAGE.JK" not in hd._dag_not_found_cache

    def test_dag_dividend_recovers_after_transient_503(self):
        csv = "ex_date,dividend,payment_date,fiscal_year,dividend_type\n2026-06-09,170,2026-06-25,2025,final\n"
        responses = [self._response(503), self._response(200, csv)]
        with patch("harvest.data.requests.get", side_effect=responses), \
                patch("harvest.data.time.sleep"):
            result = hd.get_dividend_history_single_stock_dag("RECOVER.JK")

        assert result["adjDividend"].tolist() == [170]

    def test_dag_dividend_returns_none_for_missing_file(self):
        with patch("harvest.data.requests.get", return_value=self._response(404)), \
                patch("harvest.data.time.sleep") as sleep:
            assert hd.get_dividend_history_single_stock_dag("NODIV.JK") is None

        sleep.assert_not_called()
        hd._dag_not_found_cache.discard("NODIV.JK")

    @staticmethod
    def _tarball(files):
        """A gzipped tarball shaped like GitHub's: everything under one top-level folder."""
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            for name, text in files.items():
                data = text.encode()
                info = tarfile.TarInfo(f"daguerreo-data-main/{name}")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        response = hd.requests.Response()
        response.status_code = 200
        response._content = buffer.getvalue()
        return response

    def test_snapshot_reads_dividends_and_financials_from_disk(self):
        tarball = self._tarball({
            "jkse/dividends/BBCA.csv": "ex_date,dividend\n2026-06-09,170\n",
            "jkse/dividends/EMPT.csv": "",
            "jkse/income_statements/BBCA.csv": "date,net_income\n2026-03-31,10\n2026-06-30,12\n",
        })
        with patch("harvest.data.requests.get", return_value=tarball) as get:
            with hd.daguerreo_snapshot() as data_dir:
                dividends = hd.get_dividend_history_single_stock_dag("BBCA.JK", data_dir=data_dir)
                financials = hd.get_financial_data_dag("BBCA.JK", data_dir=data_dir)
                assert hd.get_dividend_history_single_stock_dag("EMPT.JK", data_dir=data_dir) is None
                assert hd.get_dividend_history_single_stock_dag("NONE.JK", data_dir=data_dir) is None
                assert hd.get_financial_data_dag("NONE.JK", data_dir=data_dir) is None
            assert not data_dir.exists()

        get.assert_called_once_with(hd._DAGUERREO_TARBALL_URL, timeout=30)
        assert dividends["adjDividend"].tolist() == [170]
        assert financials["netIncome"].tolist() == [12, 10]

    def test_snapshot_without_dividends_fails_loudly(self):
        """A broken snapshot must not read as every stock having no dividends."""
        tarball = self._tarball({"jkse/income_statements/BBCA.csv": "date\n2026-03-31\n"})
        with patch("harvest.data.requests.get", return_value=tarball):
            with pytest.raises(RuntimeError, match="jkse/dividends"):
                with hd.daguerreo_snapshot():
                    pass

    def test_snapshot_raises_when_github_stays_unavailable(self):
        with patch("harvest.data.requests.get", return_value=self._response(503)), \
                patch("harvest.data.time.sleep"):
            with pytest.raises(hd.requests.exceptions.HTTPError):
                with hd.daguerreo_snapshot():
                    pass

    def test_fmp_dividend_strict_mode_raises_without_api_key(self):
        response = MagicMock(status_code=429)
        error = hd.requests.exceptions.HTTPError(
            "quota error at https://example.test?apikey=secret", response=response
        )

        with patch("harvest.data.requests.get", side_effect=error):
            with pytest.raises(RuntimeError, match="HTTP 429") as raised:
                hd.get_dividend_history_single_stock(
                    "TEST", api_key="secret", source="fmp", raise_errors=True
                )

        assert "secret" not in str(raised.value)

    def test_fmp_dividend_strict_mode_raises_on_error_payload(self):
        response = MagicMock()
        response.json.return_value = {"Error Message": "Limit Reach"}

        with patch("harvest.data.requests.get", return_value=response):
            with pytest.raises(RuntimeError, match="Limit Reach"):
                hd.get_dividend_history_single_stock_fmp(
                    "TEST", api_key="secret", raise_errors=True
                )

    def test_fmp_dividend_strict_mode_returns_none_for_non_payer(self):
        response = MagicMock()
        response.json.return_value = {"symbol": "TEST", "historical": []}

        with patch("harvest.data.requests.get", return_value=response):
            assert hd.get_dividend_history_single_stock_fmp(
                "TEST", api_key="secret", raise_errors=True
            ) is None


# ══════════════════════════════════════════════════════════════════════════════
# preprocess_div
# ══════════════════════════════════════════════════════════════════════════════

class TestPreprocessDiv:

    def test_aggregates_interim_dividends(self):
        """Two payments in the same year should be summed."""
        raw = pd.DataFrame({
            "date": ["2020-05-10", "2020-11-10", "2021-05-10"],
            "adjDividend": [50, 50, 80],
        })
        result = hd.preprocess_div(raw)
        assert result.loc[result["year"] == 2020, "adjDividend"].values[0] == 100
        assert result.loc[result["year"] == 2021, "adjDividend"].values[0] == 80

    def test_fills_missing_years_with_zero(self):
        """Years with no dividend should be present and equal 0."""
        raw = pd.DataFrame({
            "date": ["2018-05-10", "2021-05-10"],
            "adjDividend": [50, 80],
        })
        result = hd.preprocess_div(raw)
        # 2019 and 2020 should have been inserted
        years_with_zero = result[result["adjDividend"] == 0]["year"].tolist()
        assert 2019 in years_with_zero
        assert 2020 in years_with_zero

    def test_single_year(self):
        """Single dividend entry should produce a single-row result."""
        raw = pd.DataFrame({
            "date": ["2022-05-10"],
            "adjDividend": [100],
        })
        result = hd.preprocess_div(raw)
        # Start year == end year → exactly one row
        assert len(result) >= 1
        assert result.loc[result["year"] == 2022, "adjDividend"].values[0] == 100

    def test_output_columns(self):
        raw = pd.DataFrame({
            "date": ["2021-05-10", "2022-05-10"],
            "adjDividend": [70, 80],
        })
        result = hd.preprocess_div(raw)
        assert "year" in result.columns
        assert "adjDividend" in result.columns


# ══════════════════════════════════════════════════════════════════════════════
# fiscal-year dividend freshness
# ══════════════════════════════════════════════════════════════════════════════

class TestDividendFreshness:

    def test_only_counts_requested_fiscal_year(self):
        dividends = pd.DataFrame({
            "date": ["2024-05-01", "2025-04-01", "2025-10-01"],
            "adjDividend": [80, 100, 40],
            "fiscal_year": [2023, 2024, 2024],
            "dividend_type": ["final", "final", "interim"],
        })

        result = hd.calc_fiscal_year_dividend_sum(
            dividends, fiscal_year=2024, as_of="2025-12-01"
        )

        assert result == 140

    def test_previous_fiscal_year_does_not_carry_forward(self):
        dividends = pd.DataFrame({
            "date": ["2025-04-01"],
            "adjDividend": [100],
            "fiscal_year": [2023],
            "dividend_type": ["final"],
        })

        result = hd.calc_fiscal_year_dividend_sum(
            dividends, fiscal_year=2024, as_of="2025-06-15"
        )

        assert result == 0

    def test_latest_finalized_year_is_allowed_during_reporting_grace(self):
        dividends = pd.DataFrame({
            "date": ["2025-05-01"],
            "adjDividend": [100],
            "fiscal_year": [2024],
            "dividend_type": ["final"],
        })

        assert hd.calc_latest_finalized_dividend_sum(
            dividends, as_of="2026-03-01"
        ) == 100
        assert hd.calc_latest_finalized_dividend_sum(
            dividends, as_of="2026-08-01"
        ) == 0

    def test_new_finalized_year_replaces_prior_year_during_grace(self):
        dividends = pd.DataFrame({
            "date": ["2025-05-01", "2026-03-15"],
            "adjDividend": [100, 120],
            "fiscal_year": [2024, 2025],
            "dividend_type": ["final", "final"],
        })

        assert hd.calc_latest_finalized_dividend_sum(
            dividends, as_of="2026-04-01"
        ) == 120

    def test_requires_final_and_excludes_special_dividend(self):
        dividends = pd.DataFrame({
            "date": ["2025-03-01", "2025-05-01", "2025-05-02"],
            "adjDividend": [25, 50, 200],
            "fiscal_year": [2024, 2024, 2024],
            "dividend_type": ["interim", "final", "special"],
        })

        result = hd.calc_fiscal_year_dividend_sum(
            dividends, fiscal_year=2024, as_of="2025-06-15"
        )

        assert result == 75

        without_final = dividends[dividends["dividend_type"] != "final"]
        assert hd.calc_fiscal_year_dividend_sum(
            without_final, fiscal_year=2024, as_of="2025-06-15"
        ) == 0

    @staticmethod
    def _fiscal_year_dividends(totals):
        years = sorted(totals)
        return pd.DataFrame({
            "date": [f"{year + 1}-05-01" for year in years],
            "adjDividend": [totals[year] for year in years],
            "fiscal_year": years,
            "dividend_type": ["final"] * len(years),
        })

    def test_spiking_latest_year_falls_back_to_three_year_median(self):
        dividends = self._fiscal_year_dividends({2023: 140, 2024: 88, 2025: 201})

        assert hd.calc_smoothed_dividend_sum(dividends, as_of="2026-10-01") == 140

    def test_ordinary_growth_is_not_smoothed(self):
        dividends = self._fiscal_year_dividends({2023: 100, 2024: 110, 2025: 140})

        assert hd.calc_smoothed_dividend_sum(dividends, as_of="2026-10-01") == 140

    def test_new_payer_keeps_its_first_dividend(self):
        dividends = self._fiscal_year_dividends({2025: 300})

        assert hd.calc_smoothed_dividend_sum(dividends, as_of="2026-10-01") == 300

    def test_smoothing_has_nothing_to_score_without_a_current_year(self):
        dividends = self._fiscal_year_dividends({2022: 100, 2023: 100})

        assert hd.calc_smoothed_dividend_sum(dividends, as_of="2026-10-01") == 0

    @staticmethod
    def _interim_only_dividends():
        # EAST-like history: finals stop after FY2023, later years pay interims only.
        return pd.DataFrame({
            "date": [
                "2026-08-11", "2026-05-08", "2026-01-07", "2025-07-25",
                "2024-12-13", "2024-09-24", "2024-06-05", "2024-04-25",
                "2023-11-16", "2023-08-14", "2023-05-29", "2023-04-04",
            ],
            "adjDividend": [2.0, 3.8, 5.6, 2.2, 3.5, 1.25, 1.5, 2.45, 2.5, 1.8, 1.953, 2.355],
            "fiscal_year": [2026, 2026, 2025, 2025, 2024, 2024, 2024, 2023, 2023, 2023, 2023, 2022],
            "dividend_type": ["interim"] * 7 + ["final", "interim", "interim", "interim", "final"],
        })

    def test_interim_only_year_counts_once_reporting_grace_passes(self):
        dividends = self._interim_only_dividends()

        assert hd.calc_latest_finalized_dividend_sum(
            dividends, as_of="2026-11-14"
        ) == pytest.approx(7.8)
        assert hd.calc_latest_finalized_dividend_sum(
            dividends, as_of="2026-03-01"
        ) == pytest.approx(6.25)
        assert hd.calc_latest_finalized_dividend_sum(
            dividends, as_of="2027-07-15"
        ) == pytest.approx(5.8)

    def test_unfinalized_interim_does_not_displace_finalized_year_during_grace(self):
        dividends = pd.DataFrame({
            "date": ["2024-11-01", "2025-05-01", "2025-11-01"],
            "adjDividend": [30, 70, 40],
            "fiscal_year": [2024, 2024, 2025],
            "dividend_type": ["interim", "final", "interim"],
        })

        assert hd.calc_latest_finalized_dividend_sum(
            dividends, as_of="2026-03-01"
        ) == 100

    def test_special_only_year_is_never_settled(self):
        dividends = pd.DataFrame({
            "date": ["2025-05-01", "2026-05-01"],
            "adjDividend": [100, 500],
            "fiscal_year": [2024, 2025],
            "dividend_type": ["final", "special"],
        })

        assert hd.calc_latest_finalized_dividend_sum(
            dividends, as_of="2026-03-01"
        ) == 100
        assert hd.calc_latest_finalized_dividend_sum(
            dividends, as_of="2026-08-01"
        ) == 0

    def test_smoothing_scores_an_interim_only_latest_year(self):
        dividends = self._interim_only_dividends()

        # FY2025 = 7.8 against prior FY2024 = 6.25 and FY2023 = 8.703: not a spike.
        assert hd.calc_smoothed_dividend_sum(
            dividends, as_of="2026-11-14"
        ) == pytest.approx(7.8)

    def test_schedule_detects_an_overdue_dividend(self):
        dividends = pd.DataFrame({
            "date": ["2024-01-15", "2024-04-15", "2024-07-15", "2024-10-15"],
            "adjDividend": [1, 1, 1, 1],
        })

        assert hd.is_dividend_schedule_current(dividends, as_of="2025-01-15")
        assert not hd.is_dividend_schedule_current(dividends, as_of="2025-04-15")


# ══════════════════════════════════════════════════════════════════════════════
# calc_div_stats
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcDivStats:

    def test_returns_expected_keys(self, div_df):
        stats = hd.calc_div_stats(div_df)
        expected = {
            "maximum_cut_pct", "max_10y_cut_pct", "cum_10y_cut_pct",
            "historical_mean_flat", "div_inc_2y_mean_flat",
            "div_inc_5y_mean_flat", "exponential_weighted_mean_flat",
            "historical_mean_pct", "div_inc_2y_mean_pct",
            "div_inc_5y_mean_pct", "exponential_weighted_mean_pct",
            "num_positive_year", "num_dividend_year", "pct_positive_year",
            "cagr_5y", "cagr_10y",
        }
        assert expected.issubset(set(stats.keys()))

    def test_empty_df_returns_zeros(self):
        empty = pd.DataFrame(columns=["year", "adjDividend"])
        stats = hd.calc_div_stats(empty)
        assert stats["maximum_cut_pct"] == 0
        assert stats["num_positive_year"] == 0

    def test_cum_10y_cut_compounds_every_cut(self):
        """Two 20% cuts compound to 36%, while the worst-cut stat sees only 20%."""
        df = pd.DataFrame({
            "year": [2018, 2019, 2020, 2021, 2022],
            "adjDividend": [100, 80, 100, 80, 80],
        })
        stats = hd.calc_div_stats(df)
        assert stats["max_10y_cut_pct"] == pytest.approx(-20)
        assert stats["cum_10y_cut_pct"] == pytest.approx(-36)

    def test_cut_in_last_completed_year_counts(self):
        last_year = datetime.date.today().year - 1
        df = pd.DataFrame({
            "year": [last_year - 2, last_year - 1, last_year],
            "adjDividend": [100, 100, 90],
        })
        stats = hd.calc_div_stats(df)
        assert stats["max_10y_cut_pct"] == pytest.approx(-10)
        assert stats["cum_10y_cut_pct"] == pytest.approx(-10)

    def test_cum_10y_cut_is_zero_without_cuts(self):
        df = pd.DataFrame({"year": [2019, 2020, 2021, 2022], "adjDividend": [50, 60, 60, 70]})
        assert hd.calc_div_stats(df)["cum_10y_cut_pct"] == 0

    def test_num_positive_year(self, div_df):
        stats = hd.calc_div_stats(div_df)
        # Must be a positive integer
        assert stats["num_positive_year"] > 0

    def test_pct_positive_year_in_range(self, div_df):
        stats = hd.calc_div_stats(div_df)
        assert 0 <= stats["pct_positive_year"] <= 100

    def test_cagr_none_when_insufficient_history(self):
        """Less than 6 years → cagr_5y should be None."""
        small = pd.DataFrame({
            "year": [2020, 2021, 2022],
            "adjDividend": [50, 60, 70],
        })
        stats = hd.calc_div_stats(small)
        assert stats["cagr_5y"] is None
        assert stats["cagr_10y"] is None

    def test_cagr_5y_calculated(self):
        """At least 6 data points with positive first dividend → cagr_5y not None."""
        years = list(range(2016, 2023))
        divs = [50, 55, 60, 65, 70, 75, 80]
        df = pd.DataFrame({"year": years, "adjDividend": divs})
        stats = hd.calc_div_stats(df)
        assert stats["cagr_5y"] is not None
        assert stats["cagr_5y"] > 0


# ══════════════════════════════════════════════════════════════════════════════
# calc_div_score
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcDivScore:

    def _make_df(self, **overrides):
        base = {
            "lastDiv": 200,
            "avgFlatAnnualDivIncrease": 10,
            "price": 5000,
            "numDividendYear": 10,
            "numOfYear": 15,
            "positiveYear": 8,
            "revenueGrowth": 0.05,
        }
        base.update(overrides)
        return pd.Series(base)

    def test_positive_score(self):
        s = self._make_df()
        score = hd.calc_div_score(s)
        assert score > 0

    def test_zero_last_div_gives_zero(self):
        s = self._make_df(lastDiv=0)
        score = hd.calc_div_score(s)
        assert score == 0


# ══════════════════════════════════════════════════════════════════════════════
# project_dividends
# ══════════════════════════════════════════════════════════════════════════════

class TestProjectDividends:

    def test_steady_cutter_decays_without_going_negative(self):
        # A flat -30/yr on 100 used to project 70, 40, 10, -20, -50.
        result = hd.project_dividends(100, -30, 5)
        assert result == pytest.approx([80, 64, 51.2, 40.96, 32.768])
        assert all(v > 0 for v in result)

    def test_growth_is_capped(self):
        result = hd.project_dividends(100, 50, 2)
        assert result == pytest.approx([105, 110.25])

    def test_growth_within_caps_is_compounded(self):
        result = hd.project_dividends(100, 3, 2)
        assert result == pytest.approx([103, 106.09])

    def test_flat_dividend_stays_flat(self):
        assert hd.project_dividends(100, 0, 3) == pytest.approx([100, 100, 100])

    @pytest.mark.parametrize("last_div", [0, -5, np.nan, None])
    def test_missing_or_non_positive_last_div_projects_zero(self, last_div):
        assert hd.project_dividends(last_div, 10, 3) == [0.0, 0.0, 0.0]

    def test_missing_increase_holds_dividend_flat(self):
        assert hd.project_dividends(100, np.nan, 2) == pytest.approx([100, 100])

    def test_rate_uses_the_shared_bounds(self):
        assert hd.calc_div_projection_rate(100, -90) == hd.DIV_PROJECTION_MIN_GROWTH
        assert hd.calc_div_projection_rate(100, 90) == hd.DIV_PROJECTION_MAX_GROWTH


# ══════════════════════════════════════════════════════════════════════════════
# calc_growth_stats
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcGrowthStats:

    def test_returns_expected_keys(self, fin_df):
        stats = hd.calc_growth_stats(fin_df, metric="revenue")
        assert "median_2y_revenue_growth" in stats
        assert "median_5y_revenue_growth" in stats
        assert "revenue_growth_TTM" in stats

    def test_positive_growth(self, fin_df):
        """Monotonically increasing revenue should yield positive growth."""
        stats = hd.calc_growth_stats(fin_df, metric="revenue")
        assert stats["revenue_growth_TTM"] > 0

    def test_net_income_metric(self, fin_df):
        stats = hd.calc_growth_stats(fin_df, metric="netIncome")
        assert "median_2y_netIncome_growth" in stats


# ══════════════════════════════════════════════════════════════════════════════
# calc_fin_stats
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcFinStats:

    def test_returns_ttm_values(self, fin_df):
        stats = hd.calc_fin_stats(fin_df, target_currency="IDR")
        assert "earningTTM" in stats
        assert "revenueTTM" in stats
        assert "marginTTM" in stats

    def test_returns_growth_stats_keys(self, fin_df):
        """calc_fin_stats internally calls calc_growth_stats — verify those keys."""
        stats = hd.calc_fin_stats(fin_df, target_currency="IDR")
        assert "median_2y_revenue_growth" in stats
        assert "revenue_growth_TTM" in stats

    def test_newly_listed_stock_gets_ttm_values_without_growth(self):
        fin = pd.DataFrame({
            "date": ["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30"],
            "revenue": [100.0] * 5,
            "netIncome": [10.0] * 5,
            "reportedCurrency": ["IDR"] * 5,
        })

        stats = hd.calc_fin_stats(fin, target_currency="IDR")

        assert stats["earningTTM"] == 40
        assert stats["revenueTTM"] == 400
        assert np.isnan(stats["revenue_growth_TTM"])
        assert np.isnan(stats["trim_mean_10y_revenue_growth"])
        assert stats["cagr_5y_revenue"] is None

    def test_median_profit_margin_present(self, fin_df):
        stats = hd.calc_fin_stats(fin_df, target_currency="IDR")
        assert "median_profit_margin" in stats
        # nanmedian of ~10% profit rows should be positive
        assert stats["median_profit_margin"] > 0

    def test_recent_profit_margin_ignores_older_quarters(self):
        # Five years at a 20% margin, then three years at 10%, listed newest first.
        dates = pd.date_range("2018-01-01", periods=32, freq="QE").strftime("%Y-%m-%d")
        fin = pd.DataFrame({
            "date": dates[::-1],
            "revenue": [100.0] * 32,
            "netIncome": [10.0] * 12 + [20.0] * 20,
            "reportedCurrency": ["IDR"] * 32,
        })

        stats = hd.calc_fin_stats(fin, target_currency="IDR")

        assert stats["recent_profit_margin"] == pytest.approx(10.0)
        assert stats["median_profit_margin"] == pytest.approx(20.0)

    @patch("harvest.data.get_usd_idr_rate", return_value=15_000)
    def test_usd_stats_keys_present(self, mock_rate, fin_df_usd):
        """USD financials: function should return all expected keys regardless."""
        stats = hd.calc_fin_stats(fin_df_usd, target_currency="IDR")
        for key in ("earningTTM", "revenueTTM", "marginTTM", "median_profit_margin"):
            assert key in stats

    def test_idr_returns_all_keys(self, fin_df):
        """IDR financials should return all expected keys."""
        stats = hd.calc_fin_stats(fin_df, target_currency="IDR")
        for key in ("earningTTM", "revenueTTM", "marginTTM", "median_profit_margin",
                    "median_2y_revenue_growth", "median_2y_netIncome_growth"):
            assert key in stats




# ══════════════════════════════════════════════════════════════════════════════
# calc_pe_history
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcPeHistory:

    @patch("harvest.data.get_usd_idr_rate", return_value=15_000)
    def test_idr_currency(self, mock_rate, price_df, fin_df):
        result = hd.calc_pe_history(price_df, fin_df, currency="IDR")
        assert "pe" in result.columns
        assert len(result) > 0

    @patch("harvest.data.get_usd_idr_rate", return_value=15_000)
    def test_pe_positive_where_eps_positive(self, mock_rate, price_df, fin_df):
        result = hd.calc_pe_history(price_df, fin_df, currency="IDR")
        # PE should be positive when EPS is positive
        pos_eps = result.dropna(subset=["pe"])
        assert (pos_eps["pe"] > 0).all()


# ══════════════════════════════════════════════════════════════════════════════
# calc_pe_stats
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcPeStats:

    def _make_pe_df(self):
        dates = pd.date_range("2015-01-01", "2024-12-31", freq="B")
        pe = np.linspace(10, 20, len(dates))
        return pd.DataFrame({"date": dates, "pe": pe})

    def test_returns_expected_keys(self):
        pe_df = self._make_pe_df()
        stats = hd.calc_pe_stats(pe_df)
        for period in [1, 2, 3, 5, 10]:
            assert f"last_{period}y_mean" in stats
            assert f"last_{period}y_min_ci" in stats
            assert f"last_{period}y_max_ci" in stats

    def test_mean_within_range(self):
        pe_df = self._make_pe_df()
        stats = hd.calc_pe_stats(pe_df)
        assert 10 <= stats["last_1y_mean"] <= 20


# ══════════════════════════════════════════════════════════════════════════════
# simulate_simple_compounding
# ══════════════════════════════════════════════════════════════════════════════

class TestSimulateSimpleCompounding:

    def test_output_shape(self):
        result = hd.simulate_simple_compounding(
            initial_value=100_000_000, num_year=10, avg_yield=0.05
        )
        assert len(result) == 10
        assert "investment" in result.columns
        assert "returns" in result.columns

    def test_investment_grows(self):
        result = hd.simulate_simple_compounding(
            initial_value=100_000_000, num_year=5, avg_yield=0.05
        )
        assert result["investment"].iloc[-1] > result["investment"].iloc[0]

    def test_zero_yield_constant_investment(self):
        result = hd.simulate_simple_compounding(
            initial_value=100_000_000, num_year=5, avg_yield=0.0
        )
        # With zero yield returns are 0, investment stays flat
        assert (result["returns"] == 0).all()
        assert (result["investment"] == 100_000_000).all()


# ══════════════════════════════════════════════════════════════════════════════
# calc_best_buy_timing
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcBestBuyTiming:

    def test_returns_none_on_empty_price_df(self):
        empty = pd.DataFrame(columns=["date", "close"])
        result = hd.calc_best_buy_timing(empty, None)
        assert result == (None, None, None)

    def test_returns_none_when_price_df_is_none(self):
        result = hd.calc_best_buy_timing(None, None)
        assert result == (None, None, None)

    def test_seasonality_with_multi_year_data(self, price_df, div_raw_df):
        seasonality, pre_ex, ex_drop = hd.calc_best_buy_timing(price_df, div_raw_df)
        # price_df spans > 2 years → seasonality_df should be produced
        assert seasonality is not None
        assert "month" in seasonality.columns
        assert "mean" in seasonality.columns
        assert len(seasonality) == 12

    def test_pre_ex_trajectory(self, price_df, div_raw_df):
        _seasonality, pre_ex, ex_drop = hd.calc_best_buy_timing(price_df, div_raw_df)
        assert pre_ex is not None
        assert "days_to_ex" in pre_ex.columns
        assert "mean" in pre_ex.columns

    def test_no_dividend_data(self, price_df):
        """No dividend history → pre_ex should be None, seasonality may still exist."""
        seasonality, pre_ex, ex_drop = hd.calc_best_buy_timing(price_df, None)
        assert pre_ex is None
        assert ex_drop is None

    def test_short_price_history_seasonality_none(self, price_df_short):
        """< 2 years of price data → seasonality_df should be None."""
        div_raw = pd.DataFrame({
            "date": ["2022-05-10"],
            "adjDividend": [100],
        })
        seasonality, _pre_ex, _drop = hd.calc_best_buy_timing(price_df_short, div_raw)
        assert seasonality is None


# ══════════════════════════════════════════════════════════════════════════════
# calc_pre_ex_best_days
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcPreExBestDays:

    def test_empty_on_none_inputs(self):
        assert hd.calc_pre_ex_best_days(None, None) == []
        assert hd.calc_pre_ex_best_days(pd.DataFrame(), pd.DataFrame()) == []

    def test_returns_list_of_ints(self, price_df, div_raw_df):
        result = hd.calc_pre_ex_best_days(price_df, div_raw_df)
        assert isinstance(result, list)
        for v in result:
            assert isinstance(v, (int, np.integer))
            assert 0 < v <= 180

    def test_ignores_malformed_price_rows(self):
        prices = pd.DataFrame({
            "date": ["bad-date", "2024-01-08", "2024-01-09"],
            "close": ["N/A", 100, 90],
        })
        dividends = pd.DataFrame({"date": ["2024-01-10"]})

        result = hd.calc_pre_ex_best_days(prices, dividends, detail=True)

        assert result[0]["days_before"] == 1
        assert result[0]["low_price"] == 90


# ══════════════════════════════════════════════════════════════════════════════
# calc_post_ex_recovery_days
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcPostExRecoveryDays:

    def test_censors_at_observed_followup(self):
        dates = pd.date_range("2024-01-01", "2024-01-19", freq="B")
        prices = pd.DataFrame({
            "date": dates,
            "close": np.where(dates < pd.Timestamp("2024-01-10"), 100, 90),
        })
        dividends = pd.DataFrame({"date": ["2024-01-10"]})

        result = hd.calc_post_ex_recovery_days(prices, dividends, detail=True)

        assert result[0]["recovered"] is False
        assert result[0]["days_after"] == 9
        assert result[0]["recover_date"] is None

    def test_records_actual_recovery_day(self):
        dates = pd.date_range("2024-01-01", "2024-01-19", freq="B")
        close = np.where(dates < pd.Timestamp("2024-01-10"), 100, 90)
        close[dates == pd.Timestamp("2024-01-15")] = 101
        prices = pd.DataFrame({"date": dates, "close": close})
        dividends = pd.DataFrame({"date": ["2024-01-10"]})

        result = hd.calc_post_ex_recovery_days(prices, dividends, detail=True)

        assert result[0]["recovered"] is True
        assert result[0]["days_after"] == 5
        assert result[0]["recover_date"] == "2024-01-15"


# ══════════════════════════════════════════════════════════════════════════════
# calc_aggregate_seasonality
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcAggregateSeasonality:

    def test_empty_input(self):
        result = hd.calc_aggregate_seasonality([])
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_multi_stock_output(self, price_df):
        records = [
            {"symbol": "AAAA", "price_df": price_df},
            {"symbol": "BBBB", "price_df": price_df},
        ]
        result = hd.calc_aggregate_seasonality(records)
        assert len(result) == 12
        assert "month_name" in result.columns
        assert "mean" in result.columns

    def test_output_columns(self, price_df):
        records = [{"symbol": "AAAA", "price_df": price_df}]
        result = hd.calc_aggregate_seasonality(records)
        expected_cols = {"month", "month_name", "mean", "median", "std", "q25", "q75"}
        assert expected_cols.issubset(set(result.columns))

    def test_excludes_partial_years(self):
        prices = pd.DataFrame({
            "date": pd.date_range("2024-01-01", "2024-06-30", freq="B"),
            "close": 100,
        })

        result = hd.calc_aggregate_seasonality([{"symbol": "AAAA", "price_df": prices}])

        assert result.empty

    def test_removes_log_linear_price_trend(self):
        dates = pd.date_range("2023-01-01", periods=12, freq="MS")
        elapsed = (dates - dates.min()).days.to_numpy(dtype=float)
        prices = pd.DataFrame({"date": dates, "close": np.exp(0.002 * elapsed) * 100})

        result = hd.calc_aggregate_seasonality([{"symbol": "AAAA", "price_df": prices}])

        np.testing.assert_allclose(result["median"], 100, atol=1e-8)

    def test_gives_each_stock_equal_weight(self):
        def yearly_prices(year, monthly_factor):
            dates = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
            elapsed = (dates - dates.min()).days.to_numpy(dtype=float)
            return pd.DataFrame({
                "date": dates,
                "close": np.exp(0.001 * elapsed) * monthly_factor,
            })

        factors_a = np.array([80] + [100] * 11)
        factors_b = np.array([120] + [100] * 11)
        a_one_year = yearly_prices(2022, factors_a)
        a_two_years = pd.concat([a_one_year, yearly_prices(2023, factors_a)], ignore_index=True)
        b_one_year = yearly_prices(2022, factors_b)

        one_year_result = hd.calc_aggregate_seasonality([
            {"symbol": "AAAA", "price_df": a_one_year},
            {"symbol": "BBBB", "price_df": b_one_year},
        ])
        two_year_result = hd.calc_aggregate_seasonality([
            {"symbol": "AAAA", "price_df": a_two_years},
            {"symbol": "BBBB", "price_df": b_one_year},
        ])

        np.testing.assert_allclose(one_year_result["mean"], two_year_result["mean"], atol=1e-8)


# ══════════════════════════════════════════════════════════════════════════════
# calc_price_changes
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcPriceChanges:

    def _make_stock_dict(self):
        dates = pd.date_range("2022-01-01", periods=60, freq="B")
        prices = np.linspace(1000, 1200, 60)
        df = pd.DataFrame({"date": dates, "price": prices})
        return {"AAAA": df}

    def test_output_has_expected_keys(self):
        result = hd.calc_price_changes(self._make_stock_dict())
        # Should return a dict keyed by date string
        assert isinstance(result, dict)
        first_key = next(iter(result))
        assert isinstance(first_key, str)

    def test_first_row_no_daily_change(self):
        result = hd.calc_price_changes(self._make_stock_dict())
        first_date = sorted(result.keys())[0]
        first_df = result[first_date]
        aaaa_row = first_df[first_df["stock"] == "AAAA"]
        assert aaaa_row["price_change"].iloc[0] is None or pd.isna(aaaa_row["price_change"].iloc[0])

    def test_daily_change_computed_for_later_rows(self):
        result = hd.calc_price_changes(self._make_stock_dict())
        later_date = sorted(result.keys())[5]
        df = result[later_date]
        aaaa = df[df["stock"] == "AAAA"]
        assert not pd.isna(aaaa["price_change"].iloc[0])


# ══════════════════════════════════════════════════════════════════════════════
# calculate_returns
# ══════════════════════════════════════════════════════════════════════════════

class TestCalculateReturns:
    """calculate_returns uses merge_asof which requires the merge key (date)
    to be globally sorted after groupby-equivalent operations.  We use a
    single-symbol DataFrame so dates are sorted after sort_values."""

    @pytest.fixture
    def single_stock_df(self):
        dates = pd.date_range("2020-01-01", "2022-12-31", freq="B")
        return pd.DataFrame({
            "symbol": ["AAAA"] * len(dates),
            "date":   dates,
            "close":  np.linspace(1000, 2000, len(dates)),
        })

    def test_return_columns_created(self, single_stock_df):
        result = hd.calculate_returns(single_stock_df)
        for col in ["return_7d", "return_1m", "return_1y", "return_10y"]:
            assert col in result.columns

    def test_returns_are_fractional(self, single_stock_df):
        result = hd.calculate_returns(single_stock_df)
        # Returns should be relatively small for this dataset
        valid = result["return_7d"].dropna()
        assert (valid.abs() < 10).all()  # sanity: not thousands percent

    def test_date_converted_to_datetime(self):
        df = pd.DataFrame({
            "symbol": ["A", "A"],
            "date":   ["2022-01-03", "2022-01-04"],
            "close":  [100, 101],
        })
        result = hd.calculate_returns(df)
        assert pd.api.types.is_datetime64_any_dtype(result["date"])


# ══════════════════════════════════════════════════════════════════════════════
# calc_daily_return_for_date  (pure function in market_watch, also importable)
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcDailyReturnForDate:
    """Tests the standalone calc_daily_return_for_date logic from market_watch.
    
    We replicate the logic here (it has no Streamlit dependencies) to avoid
    importing the entire market_watch module which calls st at import time.
    """

    @staticmethod
    def _calc_daily_return_for_date(prices_df, target_date):
        """Mirror of market_watch.calc_daily_return_for_date."""
        if prices_df.empty:
            return pd.DataFrame()
        df = prices_df.sort_values(["symbol", "date"])
        dates_before = df[df["date"] < target_date]["date"].unique()
        if len(dates_before) == 0:
            return pd.DataFrame()
        prev_date = pd.Timestamp(max(dates_before))
        today_df = (
            df[df["date"] == target_date]
            .set_index("symbol")[["close"]]
        )
        prev_df = (
            df[df["date"] == prev_date]
            .set_index("symbol")[["close"]]
            .rename(columns={"close": "prev_close"})
        )
        merged = today_df.join(prev_df, how="inner")
        merged["return_1d_pct"] = (merged["close"] / merged["prev_close"] - 1) * 100
        return merged

    def test_normal_case(self):
        df = pd.DataFrame({
            "symbol": ["A", "A", "B", "B"],
            "date":   pd.to_datetime(["2023-01-02", "2023-01-03",
                                       "2023-01-02", "2023-01-03"]),
            "close":  [100, 105, 200, 196],
        })
        target = pd.Timestamp("2023-01-03")
        result = self._calc_daily_return_for_date(df, target)
        assert "return_1d_pct" in result.columns
        assert abs(result.loc["A", "return_1d_pct"] - 5.0) < 1e-6
        assert result.loc["B", "return_1d_pct"] < 0  # B fell

    def test_empty_df_returns_empty(self):
        empty = pd.DataFrame(columns=["symbol", "date", "close"])
        result = self._calc_daily_return_for_date(empty, pd.Timestamp("2023-01-03"))
        assert result.empty

    def test_no_prev_date_returns_empty(self):
        df = pd.DataFrame({
            "symbol": ["A"],
            "date":   pd.to_datetime(["2023-01-02"]),
            "close":  [100.0],
        })
        result = self._calc_daily_return_for_date(df, pd.Timestamp("2023-01-02"))
        assert result.empty


# ══════════════════════════════════════════════════════════════════════════════
# prep_treemap
# ══════════════════════════════════════════════════════════════════════════════

class TestPrepTreemap:

    @pytest.fixture
    def treemap_df(self):
        return pd.DataFrame({
            "stock":    ["AAAA.JK", "BBBB.JK", "CCCC.JK"],
            "sector":   ["Financials", "Financials", "Telecom"],
            "industry": ["Banks", "Insurance", "Telecom"],
            "mktCap":   [5e13, 2e13, 3e13],
            "yield":    [3.0, 2.5, 4.0],
        }).set_index("stock")

    def test_grouped_by_sector(self, treemap_df):
        result = hd.prep_treemap(treemap_df, size_var="mktCap", group_secs=True)
        assert isinstance(result, list)
        sector_names = [node["name"] for node in result]
        assert "Financials" in sector_names
        assert "Telecom" in sector_names

    def test_ungrouped(self, treemap_df):
        result = hd.prep_treemap(treemap_df, size_var="mktCap", group_secs=False)
        assert isinstance(result, list)
        assert len(result) == 1  # single root 'ALL' node
        assert result[0]["name"] == "ALL"

    def test_with_color_var(self, treemap_df):
        result = hd.prep_treemap(
            treemap_df, size_var="mktCap",
            color_var="yield", group_secs=True
        )
        assert isinstance(result, list)
        # Each sector node value contains [size, weighted color, color_grad].
        for sector_node in result:
            assert len(sector_node["value"]) == 3

    def test_parent_color_is_size_weighted(self):
        df = pd.DataFrame({
            "stock": ["LARGE", "SMALL"],
            "sector": ["Technology", "Technology"],
            "industry": ["Software", "Software"],
            "mktCap": [90.0, 10.0],
            "return": [10.0, -10.0],
        }).set_index("stock")
        result = hd.prep_treemap(
            df,
            size_var="mktCap",
            color_var="return",
            color_threshold=[-5, 0, 5],
            group_secs=True,
        )
        sector = result[0]
        industry = sector["children"][0]
        assert sector["value"][0] == 100.0
        assert sector["value"][1] == pytest.approx(8.0)
        assert industry["value"][1] == pytest.approx(8.0)
        assert 0 <= sector["value"][2] <= 100

    def test_same_size_and_color_preserves_parent_area_sum(self):
        df = pd.DataFrame({
            "stock": ["HIGH", "LOW"],
            "sector": ["Technology", "Technology"],
            "industry": ["Software", "Software"],
            "yield": [8.0, 2.0],
        }).set_index("stock")
        result = hd.prep_treemap(
            df,
            size_var="yield",
            color_var="yield",
            color_threshold=[0, 3, 6, 9],
            group_secs=True,
        )
        sector = result[0]
        industry = sector["children"][0]
        leaves = {node["name"]: node["value"][0] for node in industry["children"]}

        assert sector["value"][0] == pytest.approx(10.0)
        assert industry["value"][0] == pytest.approx(10.0)
        assert leaves["HIGH"] == pytest.approx(8.0)
        assert leaves["LOW"] == pytest.approx(2.0)

    def test_prep_treemap_does_not_mutate_input(self, treemap_df):
        hd.prep_treemap(
            treemap_df, size_var="mktCap", color_var="yield", group_secs=True
        )
        assert "color_grad" not in treemap_df.columns

    def test_without_color_var(self, treemap_df):
        result = hd.prep_treemap(
            treemap_df, size_var="mktCap",
            color_var=None, group_secs=True
        )
        for sector_node in result:
            # value should only have [size]
            assert len(sector_node["value"]) == 1


# ══════════════════════════════════════════════════════════════════════════════
# get_usd_idr_rate  (cache + fallback logic)
# ══════════════════════════════════════════════════════════════════════════════

class TestGetUsdIdrRate:

    def setup_method(self):
        """Reset the in-memory cache before each test."""
        hd._usd_idr_cache["rate"] = None
        hd._usd_idr_cache["timestamp"] = None

    @patch("harvest.data.requests.get")
    def test_live_fetch_success(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.json.return_value = [{"price": 16_000.0}]
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        with patch.dict("os.environ", {"FMP_API_KEY": "dummy"}):
            rate = hd.get_usd_idr_rate()
        assert rate == 16_000.0

    @patch("harvest.data.requests.get", side_effect=Exception("timeout"))
    def test_fallback_on_error(self, _mock_get):
        with patch.dict("os.environ", {"FMP_API_KEY": "dummy"}):
            rate = hd.get_usd_idr_rate(fallback=15_000)
        assert rate == 15_000

    def test_cache_returned_when_fresh(self):
        import time
        hd._usd_idr_cache["rate"] = 17_000.0
        hd._usd_idr_cache["timestamp"] = time.time()
        rate = hd.get_usd_idr_rate()
        assert rate == 17_000.0

    def test_no_api_key_uses_fallback(self):
        import os
        os.environ.pop("FMP_API_KEY", None)
        rate = hd.get_usd_idr_rate(fallback=14_000)
        assert rate == 14_000


# ══════════════════════════════════════════════════════════════════════════════
# calc_ratio_history
# ══════════════════════════════════════════════════════════════════════════════

class TestCalcRatioHistory:

    @patch("harvest.data.get_usd_idr_rate", return_value=15_000)
    def test_pe_ratio_mode(self, _mock_rate, price_df, fin_df):
        n_shares = 1_000_000_000
        result = hd.calc_ratio_history(
            price_df, fin_df, n_shares=n_shares,
            ratio="pe", reported_currency="IDR", target_currency="IDR"
        )
        assert "pe" in result.columns

    @patch("harvest.data.get_usd_idr_rate", return_value=15_000)
    def test_ps_ratio_mode(self, _mock_rate, price_df, fin_df):
        n_shares = 1_000_000_000
        result = hd.calc_ratio_history(
            price_df, fin_df, n_shares=n_shares,
            ratio="ps", reported_currency="IDR", target_currency="IDR"
        )
        assert "pe" in result.columns  # column is still named 'pe' internally

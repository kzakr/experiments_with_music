import pandas as pd

from src.stock_exchange.ticker_handler import TickerHandler


def test_create_tp_verify_data_from_csv(tmp_path):
    csv_path = tmp_path / "sample_predictions.csv"
    expected = pd.DataFrame(
        {
            "ticker": ["ATRA", "GPGI"],
            "_pred": [0, 0],
            "gbc_pred": [1, 1],
            "svm_pred": [1, 1],
            "ct_pred": [1, 1],
            "suma": [3, 3],
        }
    )
    expected.to_csv(csv_path, index=False)

    handler = TickerHandler()
    result = handler.create_to_verify_data(csv_path.name, str(tmp_path))

    assert result.equals(expected)


def test_remove_etf_works_for_prediction_csv_ticker_column():
    df = pd.DataFrame(
        {
            "ticker": ["AAPL", "ETF_NAME", "MSFT"],
            "dt_pred": [1, 0, 1],
        }
    )

    cleaned = TickerHandler().remove_etf(df)

    assert cleaned["ticker"].tolist() == ["AAPL", "MSFT"]


def test_return_tickers_as_string_falls_back_to_ticker_column():
    df = pd.DataFrame({"ticker": ["AAPL", "MSFT"]})

    result = TickerHandler().return_tickers_as_string(df)

    assert result == "AAPL MSFT"


def test_yahoo_handler_normalizes_intraday_datetime_column():
    from src.stock_exchange.yahoo_handler import YahooHandler

    df = pd.DataFrame(
        {
            "Datetime": ["2026-12-17 10:00:00"],
            "Ticker": ["AAPL"],
            "Open": [100.0],
            "High": [101.0],
            "Low": [99.0],
            "Close": [100.5],
            "Volume": [1000],
        }
    )

    result = YahooHandler().standardise_column_names(df)

    assert result.columns.tolist() == [
        "_date", "ticker", "open", "high", "low", "close", "volume"
    ]


def test_yahoo_handler_pivot_names_unnamed_intraday_index():
    from src.stock_exchange.yahoo_handler import YahooHandler

    columns = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume"], ["AAPL"]]
    )
    df = pd.DataFrame(
        [[100.0, 101.0, 99.0, 100.5, 1000]],
        index=pd.DatetimeIndex(["2026-12-17 10:00:00"]),
        columns=columns,
    )

    result = YahooHandler().pivot_df(df)

    assert "_date" in result.columns
    assert "level_0" not in result.columns


def test_yahoo_handler_downloads_tickers_in_batches(monkeypatch):
    from src.stock_exchange import yahoo_handler

    requested_batches = []

    def fake_download(tickers, **kwargs):
        symbols = tickers.split()
        requested_batches.append(symbols)
        columns = pd.MultiIndex.from_product(
            [["Open", "Close"], symbols], names=["Price", "Ticker"]
        )
        return pd.DataFrame(
            [[100.0] * len(columns)],
            index=pd.DatetimeIndex(["2026-12-17 10:00:00"]),
            columns=columns,
        )

    monkeypatch.setattr(yahoo_handler.yf, "download", fake_download)
    monkeypatch.setattr(yahoo_handler.time, "sleep", lambda _: None)

    result = yahoo_handler.YahooHandler(batch_size=2, batch_delay=0).get_stock_data(
        "AAPL MSFT NVDA AMD GOOGL", period="1d", interval="1h"
    )

    assert requested_batches == [["AAPL", "MSFT"], ["NVDA", "AMD"], ["GOOGL"]]
    assert isinstance(result.columns, pd.MultiIndex)

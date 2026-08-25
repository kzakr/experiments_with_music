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

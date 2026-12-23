import logging
import time
from typing import List

import yfinance as yf
import pandas as pd


logger = logging.getLogger(__name__)


class YahooHandler:
    def __init__(self, batch_size: int = 20, batch_delay: float = 2.0):
        self.batch_size = batch_size
        self.batch_delay = batch_delay

    def get_stock_data(
        self, ticker: str | List[str], period: str = "1mo", interval: str = "1d"
    ) -> pd.DataFrame:
        tickers = ticker.split() if isinstance(ticker, str) else ticker
        tickers = list(dict.fromkeys(symbol.strip() for symbol in tickers if symbol.strip()))
        if not tickers:
            return pd.DataFrame()

        batches = [
            tickers[i : i + self.batch_size]
            for i in range(0, len(tickers), self.batch_size)
        ]
        results = []
        for batch_number, batch in enumerate(batches, start=1):
            logger.info(
                "Downloading ticker batch %d/%d (%d tickers)",
                batch_number,
                len(batches),
                len(batch),
            )
            try:
                data = yf.download(
                    tickers=" ".join(batch),
                    period=period,
                    interval=interval,
                    group_by="column",
                    threads=False,
                    progress=False,
                )
            except Exception:
                logger.exception("Yahoo Finance batch %d failed", batch_number)
                data = pd.DataFrame()

            if data.empty:
                logger.warning("Yahoo Finance returned no data for batch %d", batch_number)
            else:
                if not isinstance(data.columns, pd.MultiIndex):
                    data.columns = pd.MultiIndex.from_product(
                        [data.columns, [batch[0]]], names=["Price", "Ticker"]
                    )
                results.append(data)

            if batch_number < len(batches):
                time.sleep(self.batch_delay)

        if not results:
            logger.error(
                "Yahoo Finance returned no data for any of %d tickers; "
                "the request may have been rate-limited.",
                len(tickers),
            )
            return pd.DataFrame()
        return pd.concat(results, axis=1).sort_index()
    
    def standardise_column_names(self, df: pd.DataFrame, 
                                 columns_to_keep: List[str] = ['_date', 'ticker', 'open', 'high', 'low', 'close', 'volume']) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(col).lower() for col in df.columns]
        date_columns = {"date", "datetime", "timestamp"}
        df.rename(
            columns={column: "_date" for column in df.columns if column in date_columns},
            inplace=True,
        )
        missing_columns = [column for column in columns_to_keep if column not in df.columns]
        if missing_columns:
            raise ValueError(
                f"Yahoo Finance data is missing required columns: {missing_columns}. "
                f"Available columns: {df.columns.tolist()}"
            )
        df = df[columns_to_keep]

        return df
    def pivot_df(self, df: pd.DataFrame, level:int=1) ->  pd.DataFrame:
        df = df.copy()
        if not isinstance(df.columns, pd.MultiIndex):
            df.index = df.index.rename("_date")
            return df.reset_index()

        if isinstance(df.index, pd.MultiIndex):
            index_names = list(df.index.names)
            index_names[0] = index_names[0] or "_date"
            df.index = df.index.set_names(index_names)
        else:
            df.index = df.index.rename("_date")

        result = df.stack(level=level).reset_index()
        if "_date" not in result.columns and "level_0" in result.columns:
            result.rename(columns={"level_0": "_date"}, inplace=True)
        return result
    

    
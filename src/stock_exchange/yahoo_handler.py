from typing import List

import yfinance as yf
import pandas as pd


class YahooHandler:
    def __init__(self):
        pass

    def get_stock_data(self, ticker: str, period: str = "1mo") -> pd.DataFrame:
        stock = yf.Tickers(ticker)
        return stock.history(period=period)
    
    def standardise_column_names(self, df: pd.DataFrame, 
                                 columns_to_keep: List[str] = ['_date', 'ticker', 'open', 'high', 'low', 'close', 'volume']) -> pd.DataFrame:
        df.columns = [col.lower() for col in df.columns]    
        df  = df[columns_to_keep]

        return df
    def pivot_df(self, df: pd.DataFrame, level:int=1) ->  pd.DataFrame:
        df = df.stack(level=level).reset_index()
        return df
    

    
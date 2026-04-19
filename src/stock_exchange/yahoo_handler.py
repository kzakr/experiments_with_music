import yfinance as yf
import pandas as pd


class YahooHandler:
    def __init__(self):
        pass

    def get_stock_data(self, ticker: str, period: str = "1mo") -> pd.DataFrame:
        stock = yf.Tickers(ticker)
        return stock.history(period=period)
    
    def pivot_df(self, df: pd.DataFrame, level:int=1) ->  pd.DataFrame:
        df.stack(level=level).reset_index(inplace = True)
        return df
    

    
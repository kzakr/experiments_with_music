import os
import logging

from src.stock_exchange.ticker_handler import TickerHandler
from src.stock_exchange.yahoo_handler import YahooHandler




logger = logging.getLogger(__name__)


class FilesDownloader:

    def __init__(self, tickers_operator: TickerHandler = TickerHandler(), 
                 yahoo_operator: YahooHandler = YahooHandler(), 
                 ticker_file_name: str = "nasdaq_screener_1776620449811.csv", 
                 data_dir: str = r"c:\\Users\\kzakr\\experiments_with_music\\experiments_with_music\\files\\stock_exchange",
                 period: str = "1d"):
        logger.info("FilesDownloader initialized")
        self.tickers_operator = tickers_operator
        self.yahoo_operator = yahoo_operator
        self.ticker_file_name = ticker_file_name
        self.data_dir = data_dir
        self.period = period


    def run_file(self, tickers: str = None, data_dir: str = None, period: str = None):
        if tickers is None:
            tickers = self.ticker_file_name
        if data_dir is None:
            data_dir = self.data_dir
        if period is None:
            period = self.period

        df = self.tickers_operator.get_ticker_data(tickers=tickers, data_dir=data_dir)
        df = self.tickers_operator.remove_etf(df)
        list_of_tickers = self.tickers_operator.return_tickers_as_string(df)
        ydf = self.yahoo_operator.get_stock_data(ticker=list_of_tickers, period = period)
        ydf1 = YahooHandler().pivot_df(df= ydf)
        ydf1.rename(columns={"Date": "_date"}, inplace = True)
        ydf1 = self.yahoo_operator.standardise_column_names(ydf1)
        ydf1.to_csv(os.path.join(r"C:\\Users\\kzakr\\Documents\\Airflow_Docker_integr\\airflow_tests\\dags\\yahoo_results", "yahoo_data.csv"), index=False)

import pandas as pd
import os
from typing import List
import logging

logger = logging.getLogger(__name__)


class TickerHandler:
    def __init__(self):
        logger.info("TickerHandler initialized")
    
    def from_list_ticker(self, tickers: str, data_dir: str) -> pd.DataFrame:
        logger.info(f"Loading ticker list from {tickers} in {data_dir}")
        file_path = os.path.join(data_dir, f"{tickers}.csv")
        with open(file_path, 'r') as f:
            names = [line.strip() for line in f.readlines()]
        
        df = pd.DataFrame({'Name': names})
        logger.info(f"Loaded {len(names)} tickers from {file_path}")
        return df

    def get_ticker_data(self, tickers: str, data_dir: str) -> pd.DataFrame:
        logger.info(f"Retrieving ticker data for {tickers} from {data_dir}")
        file_path = os.path.join(data_dir, f"{tickers}")
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            logger.info(f"Loaded data for {tickers} with {len(df)} rows")
            return df
        else:
            logger.error(f"Data file for ticker {tickers} not found at {file_path}")
            raise FileNotFoundError(f"Data for ticker {tickers} not found at {file_path}")
    
    def remove_etf(self, df: pd.DataFrame, filter_column: str = 'Name') -> pd.DataFrame:
        logger.info(f"Removing ETF entries from DataFrame  using column '{filter_column}'")
        filtered_df = df[(df[filter_column].str.upper() != 'ETF') & (~df[filter_column].str.contains('ETF')) 
                         & (~df[filter_column].str.contains('Trust')) & (~df[filter_column].str.contains('Fund')) & (~df[filter_column].str.contains('Shares'))]
        logger.info(f"Removed ETF entries, remaining {len(filtered_df)} rows")
        return filtered_df
    
    def return_tickers_as_list(self, df: pd.DataFrame, column_name: str = 'Symbol') -> List[str]:
        tickers_list = df[column_name].tolist()
        logger.info(f"Extracted {len(tickers_list)} tickers as list from column '{column_name}'")
        return tickers_list
    
    def return_tickers_as_string(self, df: pd.DataFrame, column_name: str = 'Symbol') -> str:
        tickers_list = self.return_tickers_as_list(df, column_name)
        tickers_string = ' '.join(str(ticker) for ticker in tickers_list)
        logger.info("Converted tickers to string")
        return tickers_string

    def save_ticker_data(self, df: pd.DataFrame, file_name: str, data_dir: str):
        file_path = os.path.join(data_dir, file_name)
        logger.info(f"Saving DataFrame with {len(df)} rows to {file_path}")
        if not os.path.exists(file_path):
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
        df.to_csv(file_path, index=False)
        logger.info(f"Data saved successfully to {file_path}")
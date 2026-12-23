import sys
from pathlib import Path

import click

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stock_exchange.files_downloader import FilesDownloader

TICKER_DATA_DIR = PROJECT_ROOT / "files" / "stock_exchange"
TICKER_FILE_SUFFIXES = ("1", "2", "3")
TICKER_FILE_PREFIX = "nasdaq_screener_1776620449811_"


@click.command()
@click.option(
    "-f",
    "--file-suffix",
    type=click.Choice(TICKER_FILE_SUFFIXES),
    prompt="Select ticker file suffix (1, 2, or 3)",
    help="Suffix of the split ticker CSV to download (1, 2, or 3).",
)
@click.option(
    "-p", "--period",
    type=str,
    default="6mo",
    help="Period for stock data download (e.g., 1d, 1mo, 6mo, 1y, etc.)"
)
@click.option(
    "-i", "--interval",
    type=str,
    default="1d",
    help="Data interval (e.g., 1d for daily, 1h for hourly)"
)
def download(file_suffix, period, interval):
    """Download stock exchange data from Yahoo Finance"""
    ticker_file = f"{TICKER_FILE_PREFIX}{file_suffix}.csv"
    downloader = FilesDownloader()
    downloader.run_file(
        tickers=ticker_file,
        data_dir=str(TICKER_DATA_DIR),
        period=period,
        interval=interval,
        output_file_name=f"yahoo_data_{file_suffix}.csv",
    )
    click.echo(f"Downloaded data using {ticker_file}.")


if __name__ == "__main__":
    download()


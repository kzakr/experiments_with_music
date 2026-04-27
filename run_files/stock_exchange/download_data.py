import click
import os

from src.stock_exchange.files_downloader import FilesDownloader


@click.command()
@click.option(
    "-p", "--period",
    type=str,
    default="6mo",
    help="Period for stock data download (e.g., 1d, 1mo, 6mo, 1y, etc.)"
)
def download(period):
    """Download stock exchange data from Yahoo Finance"""
    downloader = FilesDownloader()
    downloader.run_file(period=period)


if __name__ == "__main__":
    download()


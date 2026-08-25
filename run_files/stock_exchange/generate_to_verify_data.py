#!/usr/bin/env python3

import os
import sys
from pathlib import Path

import click

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stock_exchange.files_downloader import FilesDownloader


@click.command()
@click.option(
    "-f",
    "--file-name",
    type=str,
    required=True,
    help="Ticker CSV file name inside the directory or a full path to the CSV file.",
)
@click.option(
    "-d",
    "--data-dir",
    type=str,
    default="/home/kzakr/git/experiments_with_music/files/stock_exchange",
    help="Directory containing the ticker CSV file.",
)
@click.option(
    "-p",
    "--period",
    type=str,
    default="6mo",
    help="Period for Yahoo Finance download (e.g. 1d, 1mo, 6mo, 1y).",
)
@click.option(
    "-o",
    "--output-file",
    type=str,
    default="yahoo_data.csv",
    help="Optional filename for the generated CSV. The downloader still writes to its fixed yahoo_results directory.",
)
def generate_to_verify_data(file_name: str, data_dir: str, period: str, output_file: str):
    """Run the Yahoo downloader pipeline using a ticker CSV file."""
    if os.path.isfile(file_name):
        file_path = file_name
        file_name = os.path.basename(file_path)
        data_dir = os.path.dirname(file_path) or data_dir

    downloader = FilesDownloader()
    downloader.run_file(
        tickers=file_name,
        data_dir=data_dir,
        period=period,
        output_file_name=output_file,
    )
    click.echo(f"Yahoo data downloaded using {file_name} and saved to the output directory.")
    click.echo(f"Output file: {output_file}")


if __name__ == "__main__":
    generate_to_verify_data()

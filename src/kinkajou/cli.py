"""Console script for kinkajou."""

import typer
from rich.console import Console

app = typer.Typer()
console = Console()


@app.command()
def main() -> None:
    """Show a short package message."""
    console.print("kinkajou: experiment analysis for skewed customer metrics")


if __name__ == "__main__":
    app()

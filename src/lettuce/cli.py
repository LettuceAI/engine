"""CLI entry point for testing — terminal chat with a character.

Usage:
    python -m lettuce chat --character sherlock_holmes
    python -m lettuce chat --character-file config/characters/sherlock_holmes.yaml
    python -m lettuce stats --character sherlock_holmes
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import click
import structlog

from .identity.character import Character
from .engine import LettuceEngine, load_settings

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

log = structlog.get_logger()


def _find_character(name: str) -> Character:
    """Find a character YAML by name in config/characters/."""
    candidates = [
        Path(f"config/characters/{name}.yaml"),
        Path(f"config/characters/{name}.yml"),
    ]
    for p in candidates:
        if p.exists():
            return Character.from_yaml(p)
    raise click.ClickException(
        f"Character '{name}' not found. Looked in: {[str(c) for c in candidates]}"
    )


async def _async_input(prompt: str) -> str:
    """Run blocking input() in a thread so the event loop stays free for background tasks."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: input(prompt))


async def _run_chat(character: Character, settings: dict) -> None:
    engine = LettuceEngine(character, settings)
    await engine.setup()
    await engine.start_background_loops()

    user_name = "User"
    user_id = "cli_user"

    click.echo(f"\n--- Lettuce Engine ---")
    click.echo(f"Character: {character.name}")
    click.echo(f"Background loops: active (memory synthesis, consolidation)")
    click.echo(f"Type 'quit' or 'exit' to leave. Type '/stats' for engine stats.\n")

    try:
        while True:
            try:
                user_input = (await _async_input(f"{user_name}: ")).strip()
            except (EOFError, KeyboardInterrupt):
                click.echo("\nGoodbye.")
                break

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit"):
                click.echo("Goodbye.")
                break
            if user_input == "/stats":
                stats = await engine.get_stats()
                for k, v in stats.items():
                    click.echo(f"  {k}: {v}")
                continue

            response = await engine.respond(user_input, user_id=user_id, user_name=user_name)
            click.echo(f"\n{character.name}: {response}\n")
    finally:
        await engine.stop_background_loops()


async def _show_stats(character: Character, settings: dict) -> None:
    engine = LettuceEngine(character, settings)
    await engine.setup()
    stats = await engine.get_stats()
    for k, v in stats.items():
        click.echo(f"  {k}: {v}")


@click.group()
def main():
    """Lettuce Engine — Hyperrealistic AI Character System."""
    pass


@main.command()
@click.option("--character", "-c", help="Character name (looks in config/characters/)")
@click.option("--character-file", "-f", help="Path to character YAML file")
@click.option("--settings", "-s", default="config/settings.yaml", help="Settings YAML path")
def chat(character: str | None, character_file: str | None, settings: str) -> None:
    """Start an interactive chat with a character."""
    from dotenv import load_dotenv

    load_dotenv()

    if character_file:
        char = Character.from_yaml(character_file)
    elif character:
        char = _find_character(character)
    else:
        raise click.ClickException("Provide --character or --character-file")

    config = load_settings(settings)
    asyncio.run(_run_chat(char, config))


@main.command()
@click.option("--character", "-c", required=True, help="Character name")
@click.option("--settings", "-s", default="config/settings.yaml", help="Settings YAML path")
def stats(character: str, settings: str) -> None:
    """Show engine statistics for a character."""
    from dotenv import load_dotenv

    load_dotenv()

    char = _find_character(character)
    config = load_settings(settings)
    asyncio.run(_show_stats(char, config))


@main.command()
@click.option("--character-file", "-f", required=True, help="Path to character YAML file")
@click.option("--settings", "-s", default="config/settings.yaml", help="Settings YAML path")
def discord(character_file: str, settings: str) -> None:
    """Run the Discord bot with a character."""
    from .discord_bot.bot import run_bot

    run_bot(character_file, settings)


@main.command()
@click.option("--host", default="0.0.0.0", help="Bind address")
@click.option("--port", "-p", default=8000, type=int, help="Port number")
@click.option("--settings", "-s", default="config/settings.yaml", help="Settings YAML path")
@click.option("--reload", is_flag=True, help="Enable auto-reload (dev mode)")
def serve(host: str, port: int, settings: str, reload: bool) -> None:
    """Start the REST + WebSocket API server."""
    import uvicorn

    from dotenv import load_dotenv

    load_dotenv()

    log.info("starting_api_server", host=host, port=port, settings=settings)
    uvicorn.run(
        "lettuce.api.app:create_app",
        host=host,
        port=port,
        reload=reload,
        factory=True,
        log_level="info",
    )


if __name__ == "__main__":
    main()

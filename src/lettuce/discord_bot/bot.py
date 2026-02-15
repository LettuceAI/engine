"""Discord bot lifecycle, intents, setup, model preloading."""

from __future__ import annotations

import asyncio
from pathlib import Path

import discord
from discord.ext import commands
import structlog

from ..engine import LettuceEngine, load_settings
from ..identity.character import Character

log = structlog.get_logger()


class LettuceBot(commands.Bot):
    def __init__(self, character: Character, settings: dict):
        self.character = character
        self.settings = settings
        self.engine: LettuceEngine | None = None

        prefix = settings.get("discord", {}).get("command_prefix", "!")
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True

        super().__init__(command_prefix=prefix, intents=intents)

    async def setup_hook(self) -> None:
        """Called when the bot is starting up."""
        log.info("bot_setup_start", character=self.character.name)

        # Initialize the engine
        self.engine = LettuceEngine(self.character, self.settings)
        await self.engine.setup()
        await self.engine.start_background_loops()

        # Load cogs
        await self.load_extension("lettuce.discord_bot.cogs.conversation")
        await self.load_extension("lettuce.discord_bot.cogs.admin")
        await self.load_extension("lettuce.discord_bot.cogs.character_mgmt")

        log.info("bot_setup_complete")

    async def on_ready(self) -> None:
        log.info("bot_ready", user=str(self.user), guilds=len(self.guilds))
        activity = discord.Activity(
            type=discord.ActivityType.listening,
            name=f"as {self.character.name}",
        )
        await self.change_presence(activity=activity)

    async def close(self) -> None:
        if self.engine:
            await self.engine.stop_background_loops()
        await super().close()


def run_bot(character_path: str, settings_path: str = "config/settings.yaml") -> None:
    """Entry point for running the Discord bot."""
    from dotenv import load_dotenv
    import os

    load_dotenv()

    settings = load_settings(settings_path)
    character = Character.from_yaml(character_path)
    token = os.environ.get("DISCORD_TOKEN")

    if not token:
        raise RuntimeError("DISCORD_TOKEN not set in environment")

    bot = LettuceBot(character, settings)
    bot.run(token, log_handler=None)

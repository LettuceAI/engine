"""Message handling, typing simulation, reply threading."""

from __future__ import annotations

import asyncio

import discord
from discord.ext import commands
import structlog

log = structlog.get_logger()


class ConversationCog(commands.Cog):
    def __init__(self, bot: commands.Bot):
        self.bot = bot
        self._typing_speed_cps = bot.settings.get("discord", {}).get(
            "typing_speed_cps", 25
        )
        self._max_length = bot.settings.get("discord", {}).get(
            "max_message_length", 2000
        )

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        # Ignore own messages and bot messages
        if message.author == self.bot.user or message.author.bot:
            return

        # Check if the bot is mentioned or it's a DM
        is_mentioned = self.bot.user in message.mentions
        is_dm = isinstance(message.channel, discord.DMChannel)

        if not is_mentioned and not is_dm:
            return

        # Strip the mention from the content
        content = message.content
        if is_mentioned:
            content = content.replace(f"<@{self.bot.user.id}>", "").strip()
            content = content.replace(f"<@!{self.bot.user.id}>", "").strip()

        if not content:
            return

        user_id = str(message.author.id)
        user_name = message.author.display_name

        # Get response from engine (typing shown while waiting for LLM)
        async with message.channel.typing():
            response = await self.bot.engine.respond(
                content,
                user_id=user_id,
                user_name=user_name,
            )

        # Split into separate messages on line breaks (like real texting)
        chunks = self._split_into_messages(response)

        for i, chunk in enumerate(chunks):
            # Show typing indicator with delay proportional to chunk length
            typing_delay = min(4.0, max(0.5, len(chunk) / self._typing_speed_cps))
            async with message.channel.typing():
                await asyncio.sleep(typing_delay)

            if i == 0:
                await message.reply(chunk, mention_author=False)
            else:
                await message.channel.send(chunk)

    def _split_into_messages(self, text: str) -> list[str]:
        """Split response on line breaks into separate messages, like real texting."""
        # Split on double newlines first (paragraph breaks)
        parts = text.split("\n\n")

        # If that only gave us one chunk, try single newlines
        if len(parts) == 1:
            parts = text.split("\n")

        # Clean up and filter empties
        chunks = [p.strip() for p in parts if p.strip()]

        # If still just one chunk or splitting produced nothing, return as-is
        if not chunks:
            return [text]

        # Ensure no chunk exceeds Discord's max length
        final = []
        for chunk in chunks:
            if len(chunk) <= self._max_length:
                final.append(chunk)
            else:
                # Hard-split oversized chunks on sentence boundaries
                while len(chunk) > self._max_length:
                    sp = chunk[:self._max_length].rfind(". ")
                    if sp == -1:
                        sp = chunk[:self._max_length].rfind(" ")
                    if sp == -1:
                        sp = self._max_length
                    final.append(chunk[:sp + 1].strip())
                    chunk = chunk[sp + 1:].strip()
                if chunk:
                    final.append(chunk)

        return final


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ConversationCog(bot))

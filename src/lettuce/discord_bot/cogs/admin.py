"""Admin commands — status, memory stats, debug."""

from __future__ import annotations

import discord
from discord.ext import commands
import structlog

log = structlog.get_logger()


class AdminCog(commands.Cog):
    def __init__(self, bot: commands.Bot):
        self.bot = bot

    @commands.command(name="status")
    @commands.has_permissions(administrator=True)
    async def status(self, ctx: commands.Context) -> None:
        """Show engine status and statistics."""
        stats = await self.bot.engine.get_stats()

        embed = discord.Embed(
            title=f"Lettuce Engine — {stats['character']}",
            color=discord.Color.green(),
        )
        embed.add_field(name="Backend", value=stats["backend"], inline=True)
        embed.add_field(
            name="Memories (Vector)", value=str(stats["memories_vector"]), inline=True
        )
        embed.add_field(
            name="Memories (SQLite)", value=str(stats["memories_sqlite"]), inline=True
        )
        embed.add_field(
            name="Total Turns", value=str(stats["total_turns"]), inline=True
        )

        await ctx.send(embed=embed)

    @commands.command(name="ping")
    async def ping(self, ctx: commands.Context) -> None:
        """Check if the bot is responsive."""
        latency = round(self.bot.latency * 1000)
        await ctx.send(f"Pong. {latency}ms.")

    @commands.command(name="debug")
    @commands.has_permissions(administrator=True)
    async def debug(self, ctx: commands.Context) -> None:
        """Show debug information."""
        engine = self.bot.engine
        info = [
            f"Character: {engine.character.name}",
            f"Slug: {engine._slug}",
            f"Active conversations: {len(engine._conversations)}",
        ]
        await ctx.send("```\n" + "\n".join(info) + "\n```")

    @commands.command(name="forgetme")
    async def forgetme(self, ctx: commands.Context) -> None:
        """Delete all your data from this character's memory."""
        user_id = str(ctx.author.id)
        user_name = ctx.author.display_name

        result = await self.bot.engine.delete_user_data(user_id, user_name)

        parts = []
        if result.get("conversation_turns", 0):
            parts.append(f"{result['conversation_turns']} conversation turns")
        if result.get("memories", 0):
            parts.append(f"{result['memories']} memories")
        if result.get("relationships", 0):
            parts.append(f"{result['relationships']} relationship record(s)")

        if parts:
            summary = ", ".join(parts)
            await ctx.send(f"Done. Deleted {summary}. It's like we never met.")
        else:
            await ctx.send("I don't have any data about you to delete.")


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(AdminCog(bot))

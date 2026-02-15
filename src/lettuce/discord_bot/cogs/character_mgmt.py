"""Character management — switch characters, create from seed, view info."""

from __future__ import annotations

import discord
from discord.ext import commands
import structlog

log = structlog.get_logger()


class CharacterMgmtCog(commands.Cog):
    def __init__(self, bot: commands.Bot):
        self.bot = bot

    @commands.command(name="character")
    async def character_info(self, ctx: commands.Context) -> None:
        """Show current character information."""
        char = self.bot.character
        embed = discord.Embed(
            title=char.name,
            description=char.role or "No role specified",
            color=discord.Color.blue(),
        )
        embed.add_field(name="Era", value=char.era, inline=True)
        if char.personality_traits:
            embed.add_field(
                name="Traits",
                value=", ".join(char.personality_traits[:5]),
                inline=False,
            )
        if char.knowledge_domains:
            embed.add_field(
                name="Knowledge",
                value=", ".join(char.knowledge_domains[:5]),
                inline=False,
            )
        await ctx.send(embed=embed)

    @commands.command(name="memories")
    @commands.has_permissions(administrator=True)
    async def memories_info(self, ctx: commands.Context) -> None:
        """Show memory statistics."""
        stats = await self.bot.engine.get_stats()
        await ctx.send(
            f"Memories: {stats['memories_vector']} in vector store, "
            f"{stats['memories_sqlite']} in SQLite. "
            f"Total conversation turns: {stats['total_turns']}."
        )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(CharacterMgmtCog(bot))

import asyncio
import logging
import os

import discord
from discord.ext import commands
from dotenv import load_dotenv

from maintidoc.agent import ask

load_dotenv()

TOKEN = os.getenv("DISCORD_BOT_TOKEN")

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("maintidoc.discord")


intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(
    command_prefix="!",
    intents=intents,
    help_command=None,
)


async def send_long_message(ctx, message):
    max_length = 1900
    for start_index in range(0, len(message), max_length):
        await ctx.reply(
            message[start_index:start_index + max_length],
            mention_author=False,
        )


@bot.event
async def on_ready():
    logger.info("Bot Discord MaintiDoc connecté : %s", bot.user)


@bot.command(name="aide")
async def aide(ctx):
    await ctx.reply(
        "Bonjour ! Je suis le bot MaintiDoc.\n\n"
        "Pose une question sur la documentation de maintenance SAN.\n"
        "Je fournirai une réponse accompagnée de ses sources.\n\n"
        "Utilise !aide pour afficher ce message.",
        mention_author=False,
    )


@bot.event
async def on_message(message):
    if message.author.bot:
        return

    await bot.process_commands(message)

    if message.content.startswith("!"):
        return

    question = message.content.strip()

    if not question:
        return

    if len(question) > 2000:
        await message.reply(
            "Ta question dépasse la limite de 2000 caractères.",
            mention_author=False,
        )
        return

    status_message = await message.reply(
        "⏳ Recherche dans la documentation MaintiDoc...",
        mention_author=False,
    )

    try:
        result = await asyncio.to_thread(ask, question, role="viewer")

        if not isinstance(result, dict):
            raise ValueError("Format de réponse invalide")

        answer = result.get("answer", "Aucune réponse disponible.")
        status = result.get("status", "unknown")
        citations = result.get("citations", [])
        uncertainties = result.get("uncertainties", [])
        clarification = result.get("clarification_question")

        response = f"🤖 **MaintiDoc**\n\n{answer}"

        if status == "answered" and citations:
            response += "\n\n📚 **Sources documentaires :**\n"
            response += "\n".join(f"• {item}" for item in citations)

        if uncertainties:
            response += "\n\n⚠️ **Limites :**\n"
            response += "\n".join(f"• {item}" for item in uncertainties)

        if clarification:
            response += f"\n\n❓ {clarification}"

        await status_message.delete()
        await send_long_message(message, response)

    except Exception:
        logger.exception("Erreur lors du traitement d'une question Discord")
        await status_message.edit(
            content="❌ Le service MaintiDoc est momentanément indisponible. Réessaie plus tard."
        )


def main():
    if not TOKEN:
        raise RuntimeError("DISCORD_BOT_TOKEN absent du fichier .env")

    bot.run(TOKEN)


if __name__ == "__main__":
    main()

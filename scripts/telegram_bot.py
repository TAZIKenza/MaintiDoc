import asyncio
import logging
import os

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from maintidoc.agent import ask


load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("maintidoc.telegram")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Bonjour ! Je suis le bot MaintiDoc.\n\n"
        "Pose-moi une question sur la documentation de maintenance SAN.\n"
        "Je fournirai une réponse accompagnée de ses sources documentaires."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Envoie simplement ta question sur la maintenance SAN.\n"
        "Je recherche les informations dans la documentation MaintiDoc."
    )


async def send_long_message(update: Update, message: str):
    max_length = 4000

    for start_index in range(0, len(message), max_length):
        await update.message.reply_text(
            message[start_index:start_index + max_length]
        )


async def handle_question(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    question = (update.message.text or "").strip()

    if not question:
        return

    if len(question) > 2000:
        await update.message.reply_text(
            "Ta question dépasse la limite de 2000 caractères. "
            "Merci de la raccourcir."
        )
        return

    status_message = await update.message.reply_text(
        "⏳ Recherche dans la documentation MaintiDoc..."
    )

    try:
        result = await asyncio.to_thread(
            ask,
            question,
            role="viewer",
        )

        if not isinstance(result, dict):
            raise ValueError("Format de réponse invalide")

        answer = result.get(
            "answer",
            "Aucune réponse disponible.",
        )

        status = result.get("status", "unknown")
        citations = result.get("citations", [])
        uncertainties = result.get("uncertainties", [])
        clarification = result.get("clarification_question")

        response = f"🤖 MaintiDoc\n\n{answer}"

        if status == "answered" and citations:
            response += "\n\n📚 Sources documentaires :"
            response += "\n" + "\n".join(
                f"• {citation}"
                for citation in citations
            )

        if uncertainties:
            response += "\n\n⚠️ Limites :"
            response += "\n" + "\n".join(
                f"• {item}" for item in uncertainties
            )

        if clarification:
            response += f"\n\n❓ {clarification}"

        await status_message.delete()
        await send_long_message(update, response)

    except Exception:
        logger.exception("Erreur lors du traitement d'une question Telegram")

        await status_message.edit_text(
            "❌ Le service MaintiDoc est momentanément indisponible. "
            "Merci de réessayer plus tard."
        )


def main():
    if not TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN absent du fichier .env"
        )

    application = (
        Application.builder()
        .token(TOKEN)
        .build()
    )

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_question)
    )

    logger.info("Bot Telegram MaintiDoc démarré.")

    application.run_polling()


if __name__ == "__main__":
    main()

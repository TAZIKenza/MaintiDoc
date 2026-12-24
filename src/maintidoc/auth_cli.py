from getpass import getpass

from .auth import create_user, has_user


def main():
    print("\n===== CONFIGURATION DU COMPTE MAINTIDOC =====\n")

    if has_user():
        print("Un compte existe déjà. Création refusée.")
        return 1

    username = input("Identifiant : ").strip()

    password = getpass("Mot de passe (12 caractères minimum) : ")
    confirmation = getpass("Confirmer le mot de passe : ")

    if password != confirmation:
        print("Les deux mots de passe ne correspondent pas.")
        return 1

    try:
        create_user(username, password)

    except ValueError as error:
        print(f"Création impossible : {error}")
        return 1

    print("\nCompte MaintiDoc créé avec succès.")
    print("Vous pouvez maintenant vous connecter à l'application.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

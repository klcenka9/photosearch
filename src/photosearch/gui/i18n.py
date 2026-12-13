"""Interface language. English strings are the keys; Czech is looked up here."""

import logging

from PySide6.QtCore import QCoreApplication, QLibraryInfo, QTranslator

log = logging.getLogger(__name__)
_CONTEXT = "PhotoSearch"

LANGUAGES = {"en": "English", "cs": "Čeština"}


def tr(text: str) -> str:
    """Translate an interface string into the chosen language."""
    return QCoreApplication.translate(_CONTEXT, text)


class _DictTranslator(QTranslator):
    def translate(self, context, source, disambiguation=None, n=-1):
        # None lets Qt's own translator (or the English source) handle it.
        return CZECH.get(source) if context == _CONTEXT else None

    def isEmpty(self) -> bool:
        return False


def install_language(application: QCoreApplication, language: str) -> list[QTranslator]:
    """Install the translators for `language`; English needs none."""
    if language != "cs":
        return []
    installed: list[QTranslator] = []
    standard = QTranslator(application)  # OK, Cancel, Yes, No ...
    if standard.load("qtbase_cs", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        installed.append(standard)
    else:
        log.warning("Qt's Czech translation is missing; standard buttons stay English")
    installed.append(_DictTranslator(application))
    for translator in installed:
        application.installTranslator(translator)
    return installed


CZECH = {
    # main window
    "Describe the photo, in Czech or English…": "Popište fotku česky nebo anglicky…",
    "Rerank with AI": "Přeřadit pomocí AI",
    "Sends the best candidates (reduced copies) and the query to Anthropic.":
        "Odešle nejlepší kandidáty (zmenšené kopie) a dotaz do služby Anthropic.",
    "Search": "Hledat",
    "No folder selected": "Není vybraná složka",
    "Select folder…": "Vybrat složku…",
    "Index / Update index": "Indexovat / aktualizovat",
    "Filter by EXIF date": "Filtrovat podle data EXIF",
    "From": "Od",
    "To": "Do",
    "Subfolder": "Podsložka",
    "All folders": "Všechny složky",
    "Device: {device}": "Zařízení: {device}",
    "Device: unavailable": "Zařízení: nedostupné",
    "&File": "&Soubor",
    "Re-index…": "Indexovat znovu…",
    "Quit": "Ukončit",
    "&Settings": "&Nastavení",
    "Settings…": "Nastavení…",
    "&Help": "Nápo&věda",
    "About": "O aplikaci",
    "Install a better model…": "Doinstalovat lepší model…",
    "The chosen model is downloaded now. Then index your folder again.":
        "Vybraný model se teď stáhne. Potom složku znovu zaindexujte.",
    "Standard (4.6 GB)": "Standardní (4,6 GB)",
    "Finer detail (4.6 GB, slower)": "Jemnější detaily (4,6 GB, pomalejší)",
    "Largest (7.5 GB, needs an 8 GB graphics card)": "Největší (7,5 GB, chce grafickou kartu s 8 GB)",
    "Wait for the current task to finish.": "Počkejte na dokončení probíhající úlohy.",
    "Find duplicates…": "Najít duplicity…",
    "Duplicate photos": "Duplicitní fotky",
    "Same file size": "Stejná velikost souboru",
    "Same capture date": "Stejné datum pořízení",
    "Photo": "Fotka",
    "Size": "Velikost",
    "Date": "Datum",
    "Content": "Obsah",
    "Move ticked to trash…": "Zaškrtnuté přesunout do koše…",
    "Group {number} ({count} photos)": "Skupina {number} (fotek: {count})",
    "Groups of duplicates: {count}": "Skupin duplicit: {count}",
    "identical file": "naprosto stejný soubor",
    "different content": "jiný obsah",
    "Move {count} photos to the trash?": "Přesunout do koše fotky v počtu {count}?",
    "Warning: in {count} groups every photo is ticked, so none will remain.":
        "Pozor: ve skupinách ({count}) jsou zaškrtnuté všechny fotky, takže nezůstane žádná.",
    "Moved to the trash: {count}.": "Přesunuto do koše: {count}.",
    "Not moved (changed, missing or no trash): {count}.":
        "Nepřesunuto (změněné, chybějící nebo bez koše): {count}.",
    "Wait for indexing to finish before looking for duplicates.":
        "Před hledáním duplicit počkejte na dokončení indexování.",
    "Search by photo…": "Hledat podle fotky…",
    "Find similar photos": "Najít podobné fotky",
    "Photos": "Fotky",
    "Check for updates…": "Zkontrolovat aktualizace…",
    "PhotoSearch is up to date.": "PhotoSearch je aktuální.",
    "Cannot check for updates.": "Nelze zkontrolovat aktualizace.",
    "Version {version} is available. Download and install it now? PhotoSearch will restart.":
        "Je dostupná verze {version}. Stáhnout a nainstalovat teď? PhotoSearch se restartuje.",
    "Update": "Aktualizace",
    "The update could not be downloaded.": "Aktualizaci se nepodařilo stáhnout.",
    "Downloading the update…": "Stahuje se aktualizace…",
    "Indexing is running. Use Help > Check for updates when it ends.":
        "Běží indexování. Až skončí, použijte Nápověda > Zkontrolovat aktualizace.",
    "Open log folder": "Otevřít složku s protokoly",
    "Loading the model…": "Načítá se model…",
    "Ready": "Připraveno",
    "Saving indexing progress before closing…": "Před zavřením se ukládá postup indexování…",
    "Model download failed": "Stažení modelu se nezdařilo",
    "Select the photo folder": "Vyberte složku s fotkami",
    "Wait for indexing to finish before changing the folder.":
        "Před změnou složky počkejte na dokončení indexování.",
    "Unreadable folder": "Nečitelná složka",
    "Cannot use the folder {folder}: {reason}": "Složku {folder} nelze použít: {reason}",
    'Not indexed yet: press "Index / Update index".':
        "Zatím není zaindexováno: stiskněte „Indexovat / aktualizovat“.",
    "Indexed: {count} images": "Zaindexováno: {count} obrázků",
    "Re-index": "Indexovat znovu",
    "Re-index embeds every photo again, which can take hours. Continue?":
        "Nové indexování zpracuje všechny fotky znovu, což může trvat hodiny. Pokračovat?",
    "The index was built with a different model. ": "Index byl vytvořen jiným modelem. ",
    "No GPU found": "Nenalezena grafická karta",
    "The graphics card cannot be used": "Grafickou kartu nelze použít",
    "The model cannot run on this graphics card (not enough free memory, or the card is not supported), so the processor is used. It is much slower.":
        "Model na této grafické kartě nelze spustit (nemá dost volné paměti, nebo není podporovaná), "
        "použije se procesor. Je výrazně pomalejší.",
    "No CUDA graphics card was found, so the CPU is used. Indexing a large folder will take very long.":
        "Nebyla nalezena grafická karta s CUDA, použije se procesor. "
        "Indexování velké složky bude trvat velmi dlouho.",
    "Indexing…": "Indexuje se…",
    "No folder": "Žádná složka",
    "Select and index a photo folder first.": "Nejdřív vyberte a zaindexujte složku s fotkami.",
    "Searching…": "Hledá se…",
    "Search failed": "Hledání se nezdařilo",
    "{count} results": "Výsledků: {count}",
    "No matching photos": "Nic odpovídajícího nenalezeno",
    "Reranking with AI…": "AI přeřazuje výsledky…",
    "{count} results, reranked by AI": "Výsledků: {count}, přeřazeno pomocí AI",
    "AI rerank failed ({reason}); showing the local order.":
        "AI přeřazení se nezdařilo ({reason}); zobrazeno místní pořadí.",
    "API key missing": "Chybí API klíč",
    "Wait for the current search to finish.": "Počkejte na dokončení hledání.",
    "Settings": "Nastavení",
    "Cannot save the settings: {reason}": "Nastavení nelze uložit: {reason}",
    "Settings saved.": "Nastavení uloženo.",
    "Restart PhotoSearch to change the language.": "Jazyk se změní po restartu aplikace PhotoSearch.",
    "About PhotoSearch": "O aplikaci PhotoSearch",
    "PhotoSearch {version}\nLocal semantic photo search.\nModel: {model}":
        "PhotoSearch {version}\nMístní sémantické hledání fotek.\nModel: {model}",
    # settings dialog
    "Model": "Model",
    "Batch size": "Velikost dávky",
    "Anthropic API key": "API klíč Anthropic",
    "Language": "Jazyk",
    "Empty = use ANTHROPIC_API_KEY": "Prázdné = použije se ANTHROPIC_API_KEY",
    "All listed models understand Czech. Changing the model means indexing again. "
    "The API key is saved as plain text in config.toml.":
        "Všechny nabízené modely rozumí češtině. Po změně modelu je nutné indexovat znovu. "
        "API klíč se ukládá v čitelné podobě do config.toml.",
    # preview
    "Fit": "Přizpůsobit",
    "Path:": "Cesta:",
    "Size:": "Velikost:",
    "EXIF date:": "Datum EXIF:",
    "Open image": "Otevřít obrázek",
    "Open in file manager": "Otevřít ve správci souborů",
    "Copy path": "Kopírovat cestu",
    "Cannot show {name}": "Nelze zobrazit {name}",
    # tiles
    "loading": "načítá se",
    "no preview": "bez náhledu",
    "score {score}": "shoda {score}",
    # indexing and download dialogs
    "Indexing photos": "Indexování fotek",
    "Loading the model and scanning the folder…": "Načítá se model a prochází složka…",
    "Pause": "Pozastavit",
    "Resume": "Pokračovat",
    "Cancel": "Zrušit",
    "Close": "Zavřít",
    "Paused": "Pozastaveno",
    "Cancelling; saving progress…": "Ruší se; ukládá se postup…",
    "Indexing {done} of {total}": "Indexuje se {done} z {total}",
    "{rate} images/s, about {left} left": "{rate} obrázků/s, zbývá asi {left}",
    "Cancelled. Progress is saved; run the update again to continue.":
        "Zrušeno. Postup je uložený; pro pokračování spusťte aktualizaci znovu.",
    "Done. {indexed} indexed, {known} already known, {removed} removed.":
        "Hotovo. Zaindexováno: {indexed}, už známé: {known}, odstraněné: {removed}.",
    " {failed} files could not be read (see errors.log).":
        " Nepodařilo se přečíst souborů: {failed} (viz errors.log).",
    "Downloading the model": "Stahování modelu",
    "Downloading {model}. This happens only once and can be several GB.":
        "Stahuje se {model}. Proběhne jen jednou a může jít o několik GB.",
    "{done} of {total} MB": "{done} z {total} MB",
    # errors
    "Something went wrong. Details are in the log.": "Něco se pokazilo. Podrobnosti jsou v protokolu.",
    "Something went wrong. Details are in the log (Help > Open log folder).":
        "Něco se pokazilo. Podrobnosti jsou v protokolu (Nápověda > Otevřít složku s protokoly).",
    "The graphics card ran out of memory. Lower the batch size or close other programs.":
        "Grafické kartě došla paměť. Snižte velikost dávky nebo zavřete jiné programy.",
    "FolderError": "Složku nelze použít.",
    "NoIndexError": "Tato složka ještě není zaindexovaná.",
    "ModelMismatchError": "Index byl vytvořen jiným modelem; je potřeba indexovat znovu.",
    "ModelLoadError": "Model se nepodařilo stáhnout nebo načíst.",
    "MissingApiKeyError":
        "Pro AI přeřazení je potřeba API klíč Anthropic. Zadejte ho v Nastavení nebo "
        "nastavte proměnnou prostředí ANTHROPIC_API_KEY.",
    "the API key was rejected": "API klíč byl odmítnut",
    "the API rate limit was reached": "byl dosažen limit požadavků API",
    "no connection to the API": "nelze se připojit k API",
    "the API returned an error": "API vrátilo chybu",
    "the request could not be sent": "požadavek se nepodařilo odeslat",
    "the model did not finish its answer": "model nedokončil odpověď",
    "the model's answer was not usable": "odpověď modelu nešla použít",
}

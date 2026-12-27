#!/bin/zsh
# Surveillance quotidienne de Didomena (EHESS). Copie installée : ~/.local/share/watch-didomena/ (hors ~/Documents, que macOS interdit aux tâches launchd),
# lancée chaque jour à 9h03 par ~/Library/LaunchAgents/fr.mathieu.watch-didomena.plist.
# Jeu visé : « A GIS reconstruction of the Cassini "Carte de France" sheet No. 52 », doi:10.25721/65a8-5q97
#   -> https://didomena.ehess.fr/concern/data_sets/r781wg41t
# Si le site répond : sauvegarde la notice, télécharge chaque fichier (liens /downloads/<id> de Hyrax),
# notifie macOS, puis pose un drapeau `.done` pour ne plus rien faire les jours suivants.
# Désinstaller : launchctl bootout gui/$(id -u)/fr.mathieu.watch-didomena ; rm ~/Library/LaunchAgents/fr.mathieu.watch-didomena.plist

DEST="$HOME/.local/share/watch-didomena/fichiers"
URL="https://didomena.ehess.fr/concern/data_sets/r781wg41t"
LOG="$DEST/watch.log"
mkdir -p "$DEST"
[ -f "$DEST/.done" ] && exit 0

notify() { osascript -e "display notification \"$1\" with title \"Didomena (mini-mémoire SIG)\""; }
stamp() { date "+%Y-%m-%d %H:%M"; }

code=$(curl -s -o "$DEST/notice.html" -w "%{http_code}" --max-time 60 -A "mini-memoire-sig/0.1" "$URL")
if [ "$code" != 200 ]; then
  echo "$(stamp) injoignable (HTTP $code)" >> "$LOG"
  rm -f "$DEST/notice.html"
  exit 0
fi

echo "$(stamp) EN LIGNE, téléchargement" >> "$LOG"
ids=($(grep -oE '/downloads/[A-Za-z0-9]+' "$DEST/notice.html" | sort -u | sed 's#/downloads/##'))
n=0
for id in $ids; do
  sleep 3
  if curl -sS -f -L -J -O --output-dir "$DEST" --max-time 3600 -A "mini-memoire-sig/0.1" "https://didomena.ehess.fr/downloads/$id" >> "$LOG" 2>&1; then
    n=$((n + 1)); echo "$(stamp)   ok $id" >> "$LOG"
  else
    echo "$(stamp)   ÉCHEC $id" >> "$LOG"
  fi
done

if [ ${#ids} -gt 0 ] && [ $n -eq ${#ids} ]; then
  touch "$DEST/.done"
  notify "Planche 52 téléchargée : $n fichier(s) dans ~/.local/share/watch-didomena/fichiers (à ranger dans data/sources/cassini_f52_didomena)"
else
  notify "Site en ligne mais $n/${#ids} fichier(s) récupéré(s) : voir watch.log, téléchargement manuel possible"
fi

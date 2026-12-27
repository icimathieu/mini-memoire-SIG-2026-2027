#!/bin/bash
# Watchdog + rapport horaire de la lecture des noms (étape 3) sur macbookair-server. Lancé toutes les 5 min par un LaunchAgent.
# - relance le lot s'il s'est arrêté avant la fin (5 fois au plus ; lire_noms.py reprend où il en était) ;
# - coupe le lot si la batterie atteint 46 °C ou si la pression thermique atteint 3 (lire_noms.py se met déjà en pause à 43 °C) ;
# - une notification par heure, une à la fin, une en cas d'incident ; se retire tout seul à la fin.
# Sujet ntfy lu dans ~/state/ntfy_topic.txt (jamais ici). Test : bash suivi_lecture.sh --rapport
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
D=$HOME/mini-memoire_SIG; E=$D/etat_suivi; L=fr.sig.suivi-lecture; mkdir -p "$E"; cd "$D" || exit 1
T=$(cat "$HOME/state/ntfy_topic.txt" 2>/dev/null)
envoi() { [ -n "$T" ] && curl -s --max-time 10 -H "Title: $1" -H "Priority: $2" -H "Tags: $3" -d "$4" "https://ntfy.sh/$T" >/dev/null 2>&1; echo "$(date '+%F %T') $1 | $4" | tr '\n' ' ' >> "$E/suivi.log"; echo >> "$E/suivi.log"; }
S=$("$HOME/bench_vlm/.venv/bin/python" -I "$HOME/bench_vlm/sondes.py")
B=$(echo "$S" | sed -E 's/.*"batterie": \[([0-9.]+).*/\1/'); P=$(echo "$S" | sed -E 's/.*thermalpressurelevel ([0-9]).*/\1/')
corps() { for f in lu_*.jsonl; do echo "$(basename "$f" .jsonl | cut -c4-) : $(wc -l < "$f" | tr -d ' ')/500"; done; echo "batterie $B °C, pression thermique $P"; }
fini() { grep -q '^FIN' lot.log; }
actif() { pgrep -f lot_lecture.sh >/dev/null; }
[ "$1" = --rapport ] && { envoi "SIG : lecture des noms (test)" default books "$(corps)"; exit; }
if fini && ! actif; then
  envoi "SIG : lecture des noms terminée" default white_check_mark "$(corps)"
  rm -f "$HOME/Library/LaunchAgents/$L.plist"; launchctl bootout "gui/$(id -u)/$L"; exit
fi
if [ "${B%.*}" -ge 46 ] || [ "$P" -ge 3 ]; then
  if actif; then pkill -f lot_lecture.sh; pkill -f lire_noms.py; envoi "SIG : lecture coupée, trop chaud" high thermometer "$(corps)
Reprise automatique sous 41 °C."; fi
  exit
fi
if ! actif && [ "${B%.*}" -lt 41 ]; then
  N=$(cat "$E/relances" 2>/dev/null || echo 0)
  if [ "$N" -lt 5 ]; then
    echo $((N + 1)) > "$E/relances"; nohup caffeinate -i zsh lot_lecture.sh >> lot.log 2>&1 < /dev/null &
    envoi "SIG : lecture relancée ($((N + 1))/5)" default repeat "$(corps)"
  elif [ ! -f "$E/abandon" ]; then touch "$E/abandon"; envoi "SIG : lecture arrêtée après 5 relances" high warning "$(corps)"; fi
fi
H=$(date +%F_%H); [ "$(cat "$E/heure" 2>/dev/null)" = "$H" ] || { echo "$H" > "$E/heure"; envoi "SIG : lecture des noms" low books "$(corps)"; }

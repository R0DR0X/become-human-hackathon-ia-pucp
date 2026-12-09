#!/usr/bin/env bash
# Show the public leaderboard top 10 and our team's position (BECOME HUMAN).
cd "$(dirname "$0")/../.." && source .venv/bin/activate
tmp=$(mktemp -d)
kaggle competitions leaderboard hackathon-ia-pucp-2026 --download -p "$tmp" >/dev/null 2>&1 \
  && (cd "$tmp" && unzip -oq ./*.zip 2>/dev/null; true)
csv=$(ls "$tmp"/*.csv 2>/dev/null | head -1)
if [ -n "$csv" ]; then
  python - "$csv" <<'EOF'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1]).sort_values("Score", ascending=False).reset_index(drop=True)
print(f"teams: {len(df)}  top: {df.Score.iloc[0]:.5f}  10th: {df.Score.iloc[min(9, len(df)-1)]:.5f}  median: {df.Score.median():.5f}")
print(df.head(10)[["TeamName", "Score"]].to_string())
me = df[df.TeamMemberUserNames.astype(str).str.contains("rodrigopiantoanton") | df.TeamName.str.upper().str.contains("BECOME HUMAN")]
print("US:", "no submission yet" if me.empty else f"#{me.index[0] + 1}/{len(df)}  {me.Score.iloc[0]:.5f}  team={me.TeamName.iloc[0]}")
EOF
else
  kaggle competitions leaderboard hackathon-ia-pucp-2026 --show 2>&1 | sed -n 2,12p
fi
rm -rf "$tmp"

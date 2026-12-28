#!/bin/sh
# Downloads the instrument samples (GeneralUser GS by S. Christian Collins) into soundfonts/, pinned to one commit of the
# author's GitHub repository and checked by SHA-256. Its license allows use in private and commercial music; the author
# asks that people not link to the download files on his website, so this uses his GitHub repository.
set -eu
cd "$(dirname "$0")/.."
COMMIT=97049183643d5fc5a9322a69c5b09efb667c6c3a
SHA=9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe
BASE=https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/$COMMIT
mkdir -p soundfonts
if [ -f soundfonts/GeneralUser-GS.sf2 ] && echo "$SHA  soundfonts/GeneralUser-GS.sf2" | shasum -a 256 -c - >/dev/null 2>&1; then
  echo "SoundFont already here"; exit 0
fi
curl -fsSL -o soundfonts/GeneralUser-GS.sf2.part "$BASE/GeneralUser-GS.sf2"
echo "$SHA  soundfonts/GeneralUser-GS.sf2.part" | shasum -a 256 -c - >/dev/null || { echo "SoundFont checksum mismatch"; rm -f soundfonts/GeneralUser-GS.sf2.part; exit 1; }
mv soundfonts/GeneralUser-GS.sf2.part soundfonts/GeneralUser-GS.sf2
curl -fsSL -o soundfonts/LICENSE-GeneralUser-GS.txt "$BASE/documentation/LICENSE.txt"
echo "SoundFont downloaded"

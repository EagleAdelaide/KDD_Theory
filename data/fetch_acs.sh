#!/bin/bash
# Downloads the 2018 one-year ACS PUMS person files (public, US Census Bureau).
cd "$(dirname "$0")/raw/acs2018" || exit 1
for st in al ak az ar ca co ct de fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy pr; do
  f=csv_p$st.zip
  [ -s "$f" ] && continue
  curl -sS --retry 3 -o "$f.part" "https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/$f" && mv "$f.part" "$f"
done
ls | wc -l

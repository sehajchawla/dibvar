"""Write the ADQL query for the Gaia DR4 voxel DIB profiles (interstellar_medium_params) of the HEALPix-6 pixels
containing the sample stars. Run the printed query in the Gaia archive and save it as data/ism_voxels.csv.
Usage: python3 scripts/query_voxels.py data/work/<prefix>   (uses <prefix>_sweep.csv for the star list)"""
import sys, pandas as pd
s = pd.read_csv(sys.argv[1] + '_sweep.csv').source_id
hp = sorted(set((s // 2**35 // 4**6).astype(int)))
print("SELECT healpix, lc, bc, dc, n_targets, snr, ew8621int, ew8621int_lower, ew8621int_upper, ew8621, flags8621 "
      "FROM gaiadr4.interstellar_medium_params WHERE healpix IN (" + ",".join(map(str, hp)) + ")")

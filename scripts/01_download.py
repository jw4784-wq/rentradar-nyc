"""Step 1: download all raw data from NYC Open Data (Jan 2019 - May 2025).

Re-run this script if it stops: finished months and pages are skipped.
"""
from common import DATA, download, download_by_month

# 311 complaints routed to HPD. Data before 2020 is in a separate dataset.
download_by_month(
    dataset_for_year=lambda y: "76ig-c548" if y <= 2019 else "erm2-nwe9",
    date_col="created_date",
    extra_where="agency='HPD'",
    select="unique_key,created_date,closed_date,complaint_type,descriptor,status,"
           "incident_address,incident_zip,borough,bbl,latitude,longitude",
    out_root=f"{DATA}/raw/311_monthly",
    start_ym=(2019, 1), end_ym=(2025, 5),
)

# HPD housing-maintenance-code violations
download_by_month(
    dataset_for_year=lambda y: "wvxf-dwi5",
    date_col="inspectiondate",
    extra_where=None,
    select="violationid,buildingid,registrationid,bbl,bin,boroid,zip,nta,class,inspectiondate,"
           "novdescription,currentstatus,currentstatusdate,violationstatus,rentimpairing,latitude,longitude",
    out_root=f"{DATA}/raw/violations_monthly",
    start_ym=(2019, 1), end_ym=(2025, 5),
)

# PLUTO: residential buildings with 3+ units (our study set)
download("64uk-42ks", "unitsres >= 3",
         select="bbl,borough,zipcode,unitsres,unitstotal,yearbuilt,numfloors,bldgclass,ownername,latitude,longitude",
         out_dir=f"{DATA}/raw/pluto", page=50000)

# PLUTO addresses (for the app's search box)
download("64uk-42ks", "unitsres >= 3", select="bbl,address", out_dir=f"{DATA}/raw/pluto_addr", page=50000)

# HPD housing litigations (small dataset, all rows)
download("59kj-x8nc", None, f"{DATA}/raw/litigation", page=50000)

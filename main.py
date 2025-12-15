import xarray as xr

data_path = "data/data95_24All.grib"
ds_swh = xr.open_dataset(
    data_path, engine="cfgrib",
    backend_kwargs={"indexpath": ""},
    filter_by_keys={"shortName": "swh"}
)
print(ds_swh)
ds_10u = xr.open_dataset(
    data_path, engine="cfgrib",
    backend_kwargs={"indexpath": ""},
    filter_by_keys={"shortName": "10u"}
)
print(ds_10u)
ds_10v = xr.open_dataset(
    data_path, engine="cfgrib",
    backend_kwargs={"indexpath": ""},
    filter_by_keys={"shortName": "10v"}
)
print(ds_10v)

# print(ds.attrs)




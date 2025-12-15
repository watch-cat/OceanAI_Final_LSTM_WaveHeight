# grib_point_to_csv.py
from __future__ import annotations

import xarray as xr
import pandas as pd


# =========================
# 用户可改参数
# =========================
data_24All = "data/data95_24All.grib"
data_25Feb = "data/data95_25Feb.grib"
data_path = data_24All
out_csv = "data/point_timeseries_24All.csv"

TARGET_LAT = 32.0
TARGET_LON = 125.0

# 你给定的 shortName
SWH_SHORTNAME = "swh"
U_SHORTNAME = "10u"
V_SHORTNAME = "10v"


def open_var_dataset(path: str, short_name: str) -> xr.Dataset:
    """
    用 cfgrib 按 shortName 单独打开一个变量的数据集
    """
    return xr.open_dataset(
        path,
        engine="cfgrib",
        backend_kwargs={"indexpath": ""},  # 不生成索引文件
        filter_by_keys={"shortName": short_name},
    )


def ensure_point_exists(ds: xr.Dataset, lat: float, lon: float) -> None:
    """
    检查该 Dataset 的 latitude / longitude 坐标里是否包含目标点
    """
    if "latitude" not in ds.coords or "longitude" not in ds.coords:
        raise KeyError(f"Dataset missing latitude/longitude coords. coords={list(ds.coords)}")

    lat_vals = ds["latitude"].values
    lon_vals = ds["longitude"].values

    if lat not in lat_vals:
        raise ValueError(f"Target latitude={lat} not found. available={lat_vals}")
    if lon not in lon_vals:
        raise ValueError(f"Target longitude={lon} not found. available={lon_vals}")


def pick_time_coord(ds: xr.Dataset) -> str:
    """
    优先使用 valid_time（更贴近真实时间），否则用 time
    """
    if "valid_time" in ds.coords:
        return "valid_time"
    if "time" in ds.coords:
        return "time"
    raise KeyError(f"No time coordinate found. coords={list(ds.coords)}")


def extract_point_series(ds: xr.Dataset, var_name: str, lat: float, lon: float) -> pd.DataFrame:
    """
    从 (time, latitude, longitude) 变量中提取指定点位的时间序列，返回 DataFrame(time, value)
    """
    ensure_point_exists(ds, lat, lon)

    tname = pick_time_coord(ds)

    # 这里按“精确匹配”取点（你要求取每个数据都包含的 32.0 / 125.0）
    da = ds[var_name].sel(latitude=lat, longitude=lon)

    # 如果还有 step/number 等维度，尽量 squeeze 掉
    da = da.squeeze(drop=True)

    # 转成 DataFrame
    df = da.to_dataframe(name=var_name).reset_index()

    # 明确选用哪个时间列
    if "valid_time" in df.columns:
        df["time"] = df["valid_time"]
    elif "time" in df.columns:
        df["time"] = df["time"]
    else:
        raise KeyError(f"No usable time column. columns={df.columns}")

    # 只保留“最终时间列 + 数值列”
    df = df[["time", var_name]].sort_values("time")

    # print(df.columns)
    return df


def main():
    # 1) 逐变量读取
    ds_swh = open_var_dataset(data_path, SWH_SHORTNAME)
    ds_10u = open_var_dataset(data_path, U_SHORTNAME)
    ds_10v = open_var_dataset(data_path, V_SHORTNAME)

    # 2) 找到各自 dataset 里的变量名（一般等于 shortName，但这里写得更稳）
    #    例如 ds.data_vars 可能只有一个变量
    swh_var = list(ds_swh.data_vars)[0]
    u_var = list(ds_10u.data_vars)[0]
    v_var = list(ds_10v.data_vars)[0]

    # 3) 提取点位时间序列
    df_swh = extract_point_series(ds_swh, swh_var, TARGET_LAT, TARGET_LON)
    df_u = extract_point_series(ds_10u, u_var, TARGET_LAT, TARGET_LON)
    df_v = extract_point_series(ds_10v, v_var, TARGET_LAT, TARGET_LON)

    # 4) 按 time 对齐合并（inner：只保留三者共有的时间戳）
    df = df_u.merge(df_v, on="time", how="inner").merge(df_swh, on="time", how="inner")

    # 5) 统一列名：10u/10v -> u10/v10（可选，但对后续训练更舒服）
    rename_cols = {}
    if u_var == "10u":
        rename_cols["10u"] = "u10"
    if v_var == "10v":
        rename_cols["10v"] = "v10"
    if swh_var != "swh":
        rename_cols[swh_var] = "swh"
    df = df.rename(columns=rename_cols)

    # 6) 写出 CSV
    df.to_csv(out_csv, index=False)
    print(f"[OK] wrote CSV: {out_csv}")
    print(df.head())
    print(df.tail())


if __name__ == "__main__":
    main()

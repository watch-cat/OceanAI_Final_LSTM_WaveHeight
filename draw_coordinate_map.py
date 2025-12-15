import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# 目标点
lon_pt, lat_pt = 125.0, 32.0

# 视域范围
extent = [120, 128, 30, 36]  # [lon_min, lon_max, lat_min, lat_max]

# 创建画布（PlateCarree简易圆柱投影）
fig = plt.figure(figsize=(7.2, 7.2), dpi=150)
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_extent(extent, crs=ccrs.PlateCarree())

# 添加底图要素（海、陆、湖、河流）
ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="aliceblue")
ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="whitesmoke")
ax.add_feature(cfeature.LAKES.with_scale("10m"), facecolor="aliceblue", alpha=0.8)
ax.add_feature(cfeature.RIVERS.with_scale("10m"), edgecolor="lightskyblue", linewidth=0.5, alpha=0.8)

# 精确海岸线/国界（Cartopy 10m分辨率）
ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=1.0)
ax.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.6, alpha=0.8)

# 网格线与经纬度标注
gl = ax.gridlines(
    crs=ccrs.PlateCarree(),
    draw_labels=True,
    linewidth=0.6,
    color="gray",
    alpha=0.6,
    linestyle="--",
)
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {"size": 10}
gl.ylabel_style = {"size": 10}

# 标记目标点：红色五角星
ax.plot(
    lon_pt, lat_pt,
    marker="*",
    markersize=16,
    linestyle="None",
    color="red",
    markeredgecolor="black",
    markeredgewidth=0.6,
    transform=ccrs.PlateCarree(),
    label="(125°E, 32°N)"
)

# 标题/图例
ax.set_title("Prediction Point Location Map", fontsize=16, pad=10)
ax.legend(loc="lower right", frameon=True)

plt.tight_layout()
plt.show()

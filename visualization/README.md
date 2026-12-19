# HGE Lab · 多智能体回放观测站

统一展示课程项目的四个场景：SMAX、Hanabi、StS2 和 TideLife。界面使用项目内真实实验记录，无需安装前端依赖。

![SMAX 回放观测站](preview.png)

## 启动

在仓库根目录执行：

```bash
node visualization/server.mjs
```

打开 <http://127.0.0.1:8750/>。可通过环境变量修改端口：

```bash
PORT=9000 node visualization/server.mjs
```

## 交互

- 左侧切换场景；
- 空格播放或暂停，左右方向键逐帧切换；
- 时间轴可拖动，支持 0.5×、1×、2×、4×；
- SMAX 地图可点击单位查看类型、血量和动作；
- Hanabi 事件列表可点击跳转到对应回合；
- StS2 按楼层和关键操作逐步回放；
- TideLife 使用内嵌完整生态模拟器，可缩放、选择族群和查看个体。

## 数据来源

- `hge-marl/original/final_report_bundle/replay_smax.json`
- `hge-marl/original/final_report_bundle/replay_hanabi.json`
- `hge-marl/original/final_report_bundle/replay_sts2.json`
- `tidelife/TideLife.html`

服务器只绑定 `127.0.0.1`，并通过显式路由提供所需文件。

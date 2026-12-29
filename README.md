# DD监控室CE · 二路插件（分支修改版）

这是 [DD 监控室 CE](https://github.com/Lanpropro/DD_Monitor_CE) 二路插件 `match_sync` 的**分支修改版**：基于原作者 `1.5` 修改，当前版本 `2.0r11`。

本仓库仅发布比赛二路同步修改版。其他插件请从[上游仓库](https://github.com/Lanpropro/DD_Monitor_Plugins/releases)获取。

## 超级大爆💥已对石家庄第一🐷做了特殊适配功能！！！
<img width="344" height="270" alt="df1df0eef5499f33d4fc20086da0ab2c" src="https://github.com/user-attachments/assets/a14d0774-712c-42a6-9167-75d9c463b3e8" />


## 适用范围

**2.0r11 已在 DD 监控室 CE 1.1.6 修订版 1 的 Windows 正式程序中验证。** 重启后打开关注栏的「功能中心」，搜索「比赛二路」。使用自动框选时请保留宿主自带的 OpenCV 和 YuNet 模型。

`2.0r8` 新增按房间记忆画中画、自动重框、毫秒偏移显示、布局保存与恢复、重连提示和性能模式。详见[操作指南](plugins/match_sync/README.md)。

- 本体：DD 监控室 CE `0.6` 及以上，Windows 10/11
- 运行依赖：本体自带的 libmpv，以及 PyAV、NumPy、FFmpeg
- 用途：选一路比赛主画面，自动对齐多路二路直播，混合解说声音，合并带来源标记的弹幕

## 下载

- [下载比赛二路同步 2.0r11](https://github.com/Sarff11/DD_Monitor_Plugins/releases/download/match-sync-v2.0r11/match_sync-2.0r11.zip) · [发布说明](https://github.com/Sarff11/DD_Monitor_Plugins/releases/tag/match-sync-v2.0r11)
- 该版本已通过本机录播测试，尚未验证斗鱼实时直播。
- 逐版本变化：[plugins/match_sync/CHANGELOG.md](plugins/match_sync/CHANGELOG.md)
- 版本与发布规则：[docs/versioning.md](docs/versioning.md)、[docs/releases.md](docs/releases.md)

| 插件 | ID | 版本 |
| --- | --- | --- |
| 比赛二路同步 | `match_sync` | 2.0r11 |

## 修改版做了什么

- **画中画**：把二路解说的框选区域叠在主画面里，可拖动、拖右下角等比缩放，位置随设置保存；换裁剪比例时小窗原地变高变矮，不跳位
- **自动框选摄像头**　勾选后自动识别副画面中的主播摄像头，只显示该区域，并在主播移动摄像头后自动更新。斗鱼玩机器（6657）会优先查找贴边的完整摄像头小窗。
- **每路画质**：下方控制台每一路单独换档，不必切主画面，换档只重启该路
- **声道**：点按循环 原始 → 仅左 → 仅右，右键直接选，不依赖弹出菜单
- **分隔条**：弹幕栏宽度跟随光标，双击恢复默认，拖动时不再回弹

## 安装

1. 下载 [match_sync-2.0r11.zip](https://github.com/Sarff11/DD_Monitor_Plugins/releases/download/match-sync-v2.0r11/match_sync-2.0r11.zip)，选择带插件名的安装包。GitHub 自动生成的 Source code ZIP 无法直接安装。
2. 若已安装同 ID 的比赛二路插件，先备份插件目录与设置，确认使用本修改版后再卸载旧版。
3. 打开「设置 → 插件 → 装载插件」，选择下载的 ZIP。
4. 勾选插件，点「保存并重启」

手动复制时把 ZIP 里的 `match_sync/` 整个目录放进本体的 `plugins_user/` 也可以。

## 文档

- [插件说明与人工验收](plugins/match_sync/README.md)
- [更新日志](plugins/match_sync/CHANGELOG.md)
- [开发与贡献](CONTRIBUTING.md)
- [待发布更新](docs/changes/README.md)
- [仓库目录](docs/repository-layout.md)
- [发布记录](docs/releases/README.md)

## 贡献者

- [OpenAI Codex](https://openai.com/codex/) 协助实现[副路摄像头自动框选与跟踪](docs/releases/RELEASE-match-sync-v2.0r11.md)，并在 DD 监控室 CE 1.1.6 上验证插件入口和录播裁剪效果。

## 来源与许可

派生自 [Lanpropro/DD_Monitor_Plugins](https://github.com/Lanpropro/DD_Monitor_Plugins) 中的 `match_sync`，原作者 [@Lanpropro](https://github.com/Lanpropro)；修改版维护 [@Sarff11](https://github.com/Sarff11)。

保留 GNU LGPL v2.1 许可，第三方来源与声明见 [LICENSE](LICENSE) 与 [NOTICE.md](NOTICE.md)。

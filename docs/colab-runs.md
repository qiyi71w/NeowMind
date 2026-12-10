# 从服务器管 Colab 上的训练

正式训练在 Colab 的 G4 运行时上跑（ADR `0019`）。运行时随时可能被收回或被停掉，一个会话最长约 24 小时，一遍训练要跨好几个会话。`tools/colab_control.py` 跑在一台常开的服务器上，负责管一遍训练直到走完：抢运行时，准备环境，起训练或从检查点接着训，定时把检查点和存档拉回服务器、转存到 Google Drive，会话快到时长上限时换一台接着训。训练程序和留存模块的代码不为 Colab 改，只是启动时给的配置不同。

控制端只用 Python 标准库，服务器上的 Python 3.12 就能跑。

## 做法

```mermaid
flowchart LR
  subgraph colab[Colab 运行时]
    train[训练命令] --> out["/content/out/流名"]
    train -- 训练段收场时归档 --> archive["/content/archive"]
  end
  subgraph server[服务器]
    control[控制端] --> mirror[训练目录的镜像]
    control --> stage[存档的暂存]
  end
  out -- rsync，每 10 分钟 --> mirror
  archive -- rsync，新的和改过的 --> stage
  stage -- rclone，后台 --> drive[(Google Drive runs/流名)]
  mirror -- 新会话放回 --> out
```

- **不在运行时上放凭据。** Colab 的令牌、Drive 的授权和通知地址都只在服务器上；运行时上只有 SSH 公钥、代码、宿主和游戏文件。代码按配置里的 commit 从公开仓库取，所以这个 commit 要先推到公开仓库；运行时上的工作区就是那个 commit，训练段记录里的 `commit` 是真的。游戏文件每个会话传一次，会话结束随运行时销毁（ADR `0001`、`0019`）。
- **一台运行时只挂一条 SSH 连接。** Colab 同一时刻只允许一条 `colab ssh`，断开后运行时很快会被收回。控制端起一条 OpenSSH 的复用连接（ProxyCommand 是 `colab ssh --proxy-mode`）一直挂着，它就是存活信号；执行命令、rsync、传程序包都走这一条，主连接不在时直接失败，不会自己另连一条。不转发 agent、X11 和端口：运行时上的 root 这个 Colab 账号的共用者也拿得到。连接断了立刻重连，2 分钟内连不上就按会话丢失处理。每次连之前先列一遍会话，确认这台还在：colab CLI 列会话时会删掉本地记录里服务器上已经没有的会话，之后再按这个名字连，它会当成新会话另开一台。会话没列出来（请求出错、超时）不当成会话没了：这时既不连也不算丢，列会话恢复后重新给满 2 分钟。重连时授权出错，不停会话，停下等作者，resume 之后认回来。
- **留存照 [`training-design.md`](training-design.md) 的"留存和归档"。** 运行时上把 `NEOWMIND_ARCHIVE_DIR` 设成 `/content/archive`，训练程序在每个训练段收场后照常归档、清训练目录。服务器先拉训练目录的镜像（不含 `records/`、`states/`、`decisions/` 和写到一半的临时文件），再拉存档目录里新的和改过的文件：训练程序清训练目录之前已经把那些东西归进了存档，所以镜像这一轮少了的东西，随后从存档里一定拉得到。拉存档成功之前，镜像删掉、改掉的旧文件先留在 `dropped/` 里。只拉普通文件和目录：运行时上的文件共用者也动得了，链接、特殊文件和名字不对的文件不进服务器。拉到一半失败时，已经落下来的文件照样记下，之后照常传 Drive。
- **Drive 上放的就是完整存档。** `<Drive 目标>/runs/<流名>/` 的布局和另一块盘上的完整存档一样。传完、按哈希核对过之后，服务器上只留训练目录的镜像和宿主构建的包，其余删掉。Drive 上的续训检查点也只留训练目录里还有的那几份。一个流名只给一遍用：还没开始往那里传的时候，那里已经有东西、又对不上这一遍第一个训练段的开始时刻，控制端不往那里写，停下等作者。开始传之后记下来（`drive-owned`），第一次上传传到一半失败、重启之后也照样接着传。Drive 查不了（授权过期、网络、超时、一时读不了第一个训练段的记录）时只是先不传，管运行时和拉取照常，下一轮再查；控制端重启时有会话要认回，先认回再查 Drive。
- **起训练命令之前在运行时上写凭证。** 正式训练的启动条件第 8 条要 Drive 上那一份已配通，训练程序在运行时上看不到 Drive。每个会话起训练命令之前，控制端确认 Drive 上的 `runs/<流名>/` 是这一遍的，再往那里试写一个空文件、删掉；都成了才在运行时上写 `/content/drive-check.json`：流名、存档的目录（`/content/archive`）、Drive 上的位置、会话开始的时刻（运行时的时钟）和 `session_hours`。训练命令带着 `NEOWMIND_DRIVE_RECEIPT` 指向它（见 [`training-design.md`](training-design.md) 的"正式训练的启动条件"）。凭证在训练目录和存档目录之外，不随镜像带进下一个会话；运行时每个会话销毁一次，凭证在就说明是这个会话写的，整个会话里后面的训练段都认它。第 7 条也从它算这个会话还剩多久：存档目录和训练目录都在 `/content` 这一块盘上，只积这一个会话的存档。没写成凭证时训练命令照常起：正式训练被第 8 条拒绝启动（退出码 1，控制端停下等作者），试跑不查。所以换会话时 Drive 授权正好过期，正式训练会停在这里；训练中途 Drive 查不了只是先不传，见上一条。
- **传 Drive 在后台线程里。** Drive 慢下来时，查状态、按时换会话、发现断线都不受影响；拉来了还没传的先积在服务器上，超过 `backlog_alert_gb` 时通知一次。拉取和上传各自记下这一次的字节数和速度。
- **新会话从镜像接着训。** 新会话把服务器上的训练目录镜像放回运行时（上一台在拉存档之前没了时，`dropped/` 里的旧文件先放回去，留存会把它们重新归档），宿主构建的包放回运行时的存档目录（不然归档会把一直留在训练目录里的宿主构建再打一份），再用同一条训练命令从最新的一份检查点接着训。

## 一个会话

1. **抢卡。** 单账号几路错开重试配置的显卡：服务器把一个分配请求留约 30 秒才回 503，各路起步错开，任何时刻都有请求在等。这次的会话名前缀抢之前先记进状态。先抢到的留下，多抢到的当场停掉。请求超时或者账号同时持有的运行时到了上限（HTTP 412）时，先看这次的前缀下有没有已经分配到的：有就是抢到了。有请求超时被掐掉时，过一会儿再按这次的前缀清一遍。会话名以 `neowmind-` 开头，和这个 Colab 账号的共用者区分开。授权出错时不再重试、不再列会话，停下等作者；这次的前缀留在状态里，resume 之后先认回它下面已经分配到的。不用多个账号轮换（Colab 的使用条款不允许）。
2. **准备。** 装 rsync；记下显卡型号、驱动、CUDA 和 Colab 的镜像标签；传宿主包和游戏包，两端比 SHA-256；取代码，装 uv 和依赖；核对 torch 能用显卡、宿主能载入游戏；放回训练目录；Drive 试写通了就写凭证；后台起训练命令。
3. **记环境。** 显卡驱动、torch、triton 等记进这个会话的记录；和上一个会话不同时标出（`environment_changed`）并通知：换了环境，评测前要在新环境下重新取资格（ADR `0016`）。
4. **训练中。** 每 30 秒看一次连接和训练命令；每 10 分钟拉一次，拉完叫后台线程传 Drive。新的训练段一写下记录就先拉一次：会话在第一次定时拉取之前没了，下一台照样能把这一段记成意外中断。
5. **换一台。** 会话开到 `session_hours`（默认 23 小时）时，给训练程序发 SIGTERM，让它按正常停下的方式停：写检查点、归档。等它退出后最后拉一次，停掉会话，再抢下一台接着训。不等会话被收回：被收回只能回到上一份检查点，中间的步数白跑。

停会话要列会话确认它不在了才算停掉。确认不了就停下等作者，这个会话还记在状态里，作者在 Colab 上停掉它之后 resume，控制端再确认一遍、接着做。

训练命令退出后，先看运行时的训练目录里还在的 `records/`、`states/`、`decisions/`（它们不进镜像）：训练目录的 `archive.json` 里记的这个目录的文件数和字节数和现在一样、记的包已经拉到服务器上（或传到了 Drive），就算归档了；出错收场的训练段的这几种目录，留存打完包也会留在训练目录里。数不出来（目录读不了）时不当成空目录，下一轮再数。有没归档的，说明训练程序收场时归档没做成：控制端在运行时上补做一次（`neowmind.retention archive`），还不成就把这些目录原样拉到服务器上的 `unarchived/` 下，再停会话，通知后停下等作者补进存档。都归档了，再看最后收场的那份记录（训练段的记录和评测模式每次启动的记录里收场时刻最晚的）和训练目录的检查点索引（`archive.json`）里走到的累计模拟步：

| 情形 | 控制端 |
|---|---|
| 退出码 0，最后收场的是 `stopped` | 换一台接着训；不是控制端要它停的，另外通知一次 |
| 退出码 0，别的结果，检查点走到了 `--target-steps` | 这一遍走完了：都传到 Drive 后通知，停下 |
| 退出码 0，别的结果，检查点还没走到 `--target-steps` | 控制端发过停下的信号：信号撞在了半路的评测点上，换一台接着训。没发过：停下等作者 |
| 退出码不是 0（`ambiguous_step`、`error`、`format_capacity`、`checkpoint_refused`、拒绝启动、放行评测没过） | 拉完（含日志），停会话，通知，停下等作者 |
| 训练段因留存余量 `stopped` | 同上 |

会话被收回或者被停掉时，控制端发现后通知，抢下一台，从拉到的最后一份检查点接着训。训练程序启动时照常把那个没收场的训练段记成一笔意外中断。连续丢了 3 个会话，拉到的最新检查点一直没往前走，就停下等作者。

控制端自己重启（服务重启、服务器重启）后先认回还在的会话，不另抢一台；会话已经没了就按丢失处理。抢到一半重启的，认回记下的那个前缀下已经分配到的：先等过请求可能晚到的那一阵，再按前缀清一遍，只留一台。抢卡时一路授权出错，其余各路不再查前缀、不再发请求。作者在控制端停着时要求停下的，有会话就先认回来，按正常停下的方式停训练、拉完再停会话。同一遍在一台服务器上只能有一个控制端：第二个锁不住这一遍的目录，不起。

## 已知的限制

- 会话意外丢掉时，那个训练段收场之前的对局记录和房间末的状态摘要还没归档，跟着运行时一起没了。每局摘要、每批的统计、计步账本和日志是每 10 分钟拉一次的，下次启动时归进存档。
- 中断记录里丢掉的时长和模拟步，是按服务器上最后拉到的那几份文件算的，最多少算一个拉取间隔。
- 环境变了只通知，重新取资格要等评测资格的命令做好。

## 服务器上要准备的

下面用 `<home>` 指控制端的目录，建议放在一个专用用户的家目录下。

1. **工具。** uv；`uv tool install google-colab-cli --with keyrings.alt`（服务器上没有系统钥匙串，令牌以明文存在这个用户的目录里）；rclone；rsync 和 OpenSSH。
2. **Colab 登录。** 以这个用户执行一次 `colab sessions`，在浏览器里打开它给的链接授权，把授权码贴回去。这是服务器自己的一份令牌，可以单独吊销。
3. **给 `colab ssh` 的密钥。** `ssh-keygen -t ed25519 -N '' -f <home>/key/id_ed25519`。Colab 不收 RSA 密钥。
4. **rclone 的 Drive。** rclone 共享的 client_id 正在停用，每个 client_id 每秒的请求数也有限，所以要自己建一个 OAuth 客户端（Google Cloud 控制台：启用 Google Drive API，建 "Desktop app" 类型的 OAuth 客户端，照 [rclone 的说明](https://rclone.org/drive/#making-your-own-client-id) 配同意屏幕）。然后在服务器上用 `rclone config` 建一个 drive 类型的 remote，填这个 client_id 和 secret，scope 用 `drive.file`（rclone 只看得到自己建的文件）。服务器上没有浏览器：问要不要自动授权时答 n，它会给一条 `rclone authorize "drive" ...` 命令，拿到一台有浏览器的机器上执行，用存档要放的那个 Google 账号授权，再把得到的令牌贴回服务器。同意屏幕发布（PUBLISH APP）之后授权长期有效；停在 Testing 也能用，但授权约 7 天过期：过期后控制端通知"Drive 授权过期了"，拉来的先积在服务器上，用 `rclone config reconnect <remote>:` 照同样的办法重新授权。会话中途过期的，训练和拉取照常，重新授权后下一轮接着传；正好在换会话时过期的，新会话写不成凭证，正式训练被启动条件第 8 条拒绝启动，控制端停下等作者，重新授权之后还要 `resume` 并重启服务。Drive 每天大约只能传 750 GiB，按文件计每秒约 2 个；存档都打成了包，一遍训练远低于这两个限。
5. **程序包。** `<home>/packages/` 下放宿主包（宿主构建目录打成的 `neowmind-host.tar.gz`，和训练用的 commit 同一份源码构建）和游戏包（`sts2-v0.111.1.tar`：游戏目录里的 `data_sts2_windows_x86_64`、`SlayTheSpire2.pck`、`release_info.json`）。游戏包不进仓库，也不传到 Drive。
6. **通知。** 一个放 Uptime Kuma push 地址（`https://<kuma>/api/push/<token>`）的文件，只给这个用户读。监控的心跳间隔要比 `heartbeat_seconds` 长；出事推的那一次 down 要当场判 DOWN，所以不设重试。这个监控不放进公开的状态页：down 的说明里有流名、会话名和出错的细节。
7. **配置。** 每一遍一个 JSON 文件，路径是相对配置文件所在目录的：

```json
{
  "stream": "exploration-control-1",
  "commit": "0123456789abcdef0123456789abcdef01234567",
  "train_arguments": ["--run-kind", "exploration", "--target-steps", "430000000", "--network", "128x4", "--hosts", "64"],
  "home": "..",
  "drive": "neowmind-drive:NeowMind",
  "identity": "../key/id_ed25519",
  "push_url_file": "../secrets/kuma-push-url"
}
```

| 项 | 默认 | 是什么 |
|---|---|---|
| `stream`、`commit`、`train_arguments` | | 流名；完整的 40 位 commit；训练命令的参数，要有 `--target-steps`（`--host`、`--out`、`--stream` 由控制端给） |
| `home`、`drive`、`identity`、`push_url_file` | | 控制端的目录；rclone 的目标，这一遍放在它下面的 `runs/<流名>/`，要写配好的 remote（`<remote>:<路径>`），不收带参数的连接串（它会写进运行时上的凭证）；给 `colab ssh` 的私钥；放通知地址的文件，不给就不推 |
| `gpu`、`lanes`、`grab_period_seconds`、`grab_alert_hours` | `G4`、8、55、2 | 抢哪种卡、几路、每路一个周期多少秒；抢了多久还没抢到时通知一次 |
| `session_prefix`、`session_hours` | `neowmind`、23 | 会话名的前缀；会话开到多久换一台 |
| `sync_minutes`、`stop_timeout_minutes`、`reconnect_seconds` | 10、45、120 | 隔多久拉一次；发了停下的信号后等多久；断线后重连多久算丢了 |
| `backlog_alert_gb` | 20 | 服务器上积着没传 Drive 的超过多少 GiB 时通知 |
| `poll_seconds`、`heartbeat_seconds` | 30、60 | 隔多久看一次运行时；隔多久推一次 up |
| `host_package`、`game_package`、`repository`、`remote_root` | 见上 | 两个程序包在 `packages/` 里的文件名；取代码的公开仓库，要写不带凭据的 https 地址；运行时上的根目录 |

8. **服务。** 用 systemd 的模板服务，一遍一个实例：

```ini
# /etc/systemd/system/neowmind-colab@.service
[Unit]
Description=NeowMind 在 Colab 上的训练控制端（%i）
After=network-online.target
Wants=network-online.target

[Service]
User=<用户>
Environment=PATH=<用户的家目录>/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=/usr/bin/python3 <home>/bin/colab_control.py run --config <home>/config/%i.json
Restart=on-failure
RestartSec=60

[Install]
WantedBy=multi-user.target
```

控制端停下等作者、或者这一遍走完时以退出码 0 结束，服务不会再起；它自己出错退出时，systemd 一分钟后重起，重起后认回还在的会话。

Ubuntu 的自动安全更新升级 libc 这类库之后，needrestart 会重启用到旧库的服务，控制端也在其中；训练途中这样重启会断开运行时上的连接。让 needrestart 跳过它，由作者择机手动重启：

```perl
# /etc/needrestart/conf.d/neowmind-colab.conf
$nrconf{override_rc}{qr(^neowmind-colab@.+\.service$)} = 0;
```

## 命令

```sh
python3 colab_control.py run --config <配置>     # 管这一遍，直到走完或要作者处理
python3 colab_control.py status --config <配置>  # 状态、最新检查点、还没传 Drive 的文件数
python3 colab_control.py stop --config <配置>    # 按正常停下的方式停训练、拉完、停会话，然后停下等作者
python3 colab_control.py resume --config <配置>  # 处理完之后清掉停下等作者的标记，再重启服务
```

服务器上 `<home>/runs/<流名>/` 下：`control.json` 是控制端的状态和每个会话的记录（起止时刻、结果、环境、起止时的余额）；`control.lock` 是控制端运行时锁着的文件；`drive-owned` 表示已经认定 Drive 上的 `runs/<流名>/` 是这一遍的；`out/` 是训练目录的镜像；`dropped/` 是镜像删掉、改掉、还没确认进了存档的旧文件；`archive/` 是还没传完的存档；`unarchived/` 是训练程序没归档成、原样拉来的对局记录这几种目录；`sessions/<会话名>/` 下是这个会话的装环境输出、训练命令的日志和 SSH 的日志。

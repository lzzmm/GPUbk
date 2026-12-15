# 用 NAS 读取 GPU 占用提醒

电脑在同一路由器下能直接登录计算节点时，NAS 可以先试同一条出站路径。NAS 通过 SSH 读取少量指标，随后可向邮箱服务或内网 ntfy 发消息。节点无需知道 NAS 的 DHCP 地址。这个方案无需在路由器上开放入站端口，也无需在 NAS 上开收信服务。

## 两条命令试用

在安装了 GPUBK 0.2.9 或更高版本的环境中，进入本人有权使用的项目目录运行以下命令。

```sh
bk-alerts demo
bk-alerts export --output gpu-alerts
```

第一条使用合成数据。第二条创建完整的 NAS 项目，目标目录必须不存在。将导出的整个目录连同隐藏文件 `.dockerignore` 放到 NAS，真实配置另存。上述操作不会连接节点或发送消息。若使用源码检出，可以把 `bk-alerts` 换成 `PYTHONPATH=src python3 -m bk.occupancy_alerts`。

## 使用范围

文中的主机、账号、路径与公钥均为占位示例。请按站点政策核对权限、实际路径和容器
UID 映射，使用个人或专门授权的目录。将密钥、令牌、授权码和内部配置留在私有目录。
采集端只读 GPU 状态，不使用计算资源、创建预约、终止任务或更改服务配置。只有在站点
确认允许读取所需指标之后才启用采集。

## 先做一次最小检查

只检查你有权管理的一个 SSH 地址和端口。在 NAS 终端有 Python 3 时，可单独使用以下命令。将示例主机和端口换成日常登录使用的实际目标。Mac 上的 SSH 别名不一定能在 NAS 上解析。

```sh
python3 -c 'import socket,sys; s=socket.create_connection((sys.argv[1],int(sys.argv[2])),5); print("收到 SSH 响应" if s.makefile("rb").readline(256).startswith(b"SSH-2.0-") else "未确认 SSH 响应"); s.close()' compute.example.invalid 22
```

这一步不登录，也不校验服务器身份。NAS 和容器的 DNS、路由与访问策略可能不同，最终看容器内的结果。若 NAS 没有 Python，可直接用下文的 `probe`。若超时，先核对是否在用 Mac 专属的主机别名、跳板或 VPN，再核对容器的 DNS、网段冲突和校内访问策略。不打开公网访问，不跳过主机身份验证。

## 绿联 Docker 项目

这是待管理员审核的示例。默认只跑一次合成演示。没有后台自启动、监听端口、写入生产账本或处理用户任务的操作。只有选择真实采集模式时才会访问你在本地列出的节点。

1. 核对 NAS 上本人的目录和容器 UID 映射后，使用刚刚导出的 `gpu-alerts/` 目录作为构建上下文。真实配置放在项目目录外的同级私有目录 `gpu-alerts-private/`，不要放进源码库或构建上下文。镜像构建需要批准使用的镜像与软件包网络，离线环境可预先构建导入。模板中的容器 UID 10001 是示例，不能假定它对应 NAS 上的本人账号。若需调整，在 Dockerfile 和 Compose 中同时使用核实后的非特权 UID 和 GID。仅允许本人映射的身份读取私有目录、私钥和授权码文件。
2. 在 Docker 项目中加载 `compose.yaml`。保留 `command: ["demo"]`，构建并运行一次。日志应只出现一次“4 个进程”提示。命令行等价操作为 `docker compose run --rm --build observer demo`。脚本本身也可直接用 Python 3.10+ 执行 `python3 gpu-alerts/gpu_occupancy_alerts.py demo`，完全离线。
3. 将 `nodes.example.json` 的副本放到私有目录，命名为 `nodes.json`。只填一台节点的主机地址和端口。取消 Compose 中两行挂载的注释，确保最终容器以只读方式挂载到 `/run/alerts`。改为 `command: ["probe"]` 后运行一次。收到“已收到 SSH 服务响应，尚未登录”即可进入下一步。此时不用准备邮箱、密钥或 GPU 端脚本。
4. 只读采集准备好后，用 `command: ["once"]` 读一份快照，日志应显示卡数与达到显存门槛且有 SM 读数的进程数。再用 `command: ["watch"]` 观察日志，先确认规则合适。只读检测没有通知凭据时仍可运行。退出容器即停止观察，重启会重新计时。
5. 需要通知时，在私有目录添加对应的配置和授权码文件，再显式启用一个通道。Docker 项目不需要映射端口。可用 `docker compose run --rm observer probe` 或 `docker compose run --rm observer once` 一次性覆盖示例命令。

## 只读采集的前提

节点要有可用的 Linux GPUBK Python 环境，本人获准的普通账号需能读取它的配置、NVML 与必要的进程信息。实际路径依安装而定。脚本运行在宿主机 PID 命名空间。无法确认进程身份时只保留整卡指标。保留原有权限限制，不需要给该账户 sudo、Docker 管理权限或生产历史文件的写权限。

后续获准部署时，脚本使用本人已核实的项目目录。固定命令、脚本、父目录和解释器都不能由其他普通用户改写。使用已有的安装了 GPUBK 的 Python 解释器，示例中的 `-I` 会忽略用户级安装和 `PYTHONPATH`。先在节点本机以该账户确认 `bk-alerts sample` 只输出 JSON。安装了进程级采样支持时，可获得更细信息。仅有 nvidia-smi 的回退路径不能给进程归因。

若站点允许为本人账号配置固定命令，每个节点用独立的专用 SSH 密钥对。私钥只保存在 NAS 私有目录中，示例名 `id_g01`。不要使用管理员个人密钥。以下只展示本人账号中经批准的专用公钥限制格式，保留已有配置。替换为已核实的绝对路径和专用公钥。不得拼接远端传来的命令。确认服务器支持这些 OpenSSH 限制。单把密钥的命令限制无法收窄账号本身的系统权限，若本人账号的授权范围过宽，应先由站点提供合规只读入口。

```text
restrict,command="<VERIFIED_VENV>/bin/python -I -B -m bk.occupancy_alerts sample" ssh-ed25519 PUBLIC_KEY_PLACEHOLDER
```

在可信管理渠道核验节点 SSH 主机公钥。在私有目录的 `known_hosts` 中用下列格式记录已核验的公钥。第一列为程序传给 `HostKeyAlias` 的代号。不要直接信任未核对的首次连接结果。

```text
g01 ssh-ed25519 VERIFIED_HOST_PUBLIC_KEY_PLACEHOLDER
```

在私有目录的 `nodes.json` 对应条目补上 `user`，替换为实际核实的本人账号。代号用 g 加两到三位数字，最多 16 个节点，最多同时拉取 4 个。每个节点对应一行已验证的主机公钥、一把独立私钥。程序不使用个人 SSH 配置或 SSH agent。

```json
{
  "g01": {"host": "compute.example.invalid", "port": 22, "user": "observer"}
}
```

若 `probe` 成功而 `once` 失败，先检查 SSH 主机公钥、容器 UID、密钥权限、本人账号和固定命令，再核对节点 Python 环境与采集权限。不要关闭主机密钥检查。若卡数异常，检查 GPUBK 的 gpu_count 配置、设备可见性和采集源。未读到的设备不会标成空闲。

## 选择一种提醒

- 邮件适合离开校内网络后接收。把 `smtp.example.json` 的副本放在私有目录并命名为 `smtp.json`。按获准使用的发信服务填写主机、端口、发信账户和单个收件地址。服务指定隐式 TLS 时用 `implicit`，指定 STARTTLS 时用 `starttls`。使用仅限发信的授权码文件 `smtp.secret`。只支持允许账号与授权码认证的 SMTP 服务。确认校方允许转发这类摘要后才能启用 `command: ["watch", "--send", "smtp"]`。不需要外部服务器主动连入 NAS。
- 内网 ntfy 适合在实验室用浏览器接收。它是一个可自建的通知服务。需要事先有可用的 HTTPS ntfy 服务，限制为默认拒绝、专用发布账户和经授权的订阅者。将 `ntfy.example.json` 的副本命名为 `ntfy.json`，仅写入指定的内网服务与主题。将只允许发布该主题的令牌放在 `ntfy.secret`。浏览器登录该服务并订阅同一主题，允许通知。启用 `command: ["watch", "--send", "ntfy"]`。浏览器需能访问内网服务。手机离开校园后不能保证实时推送。
- 两种方式均验证 TLS 证书。内网 CA 可以在对应 JSON 中用 `"ca_file": "/run/alerts/ca.pem"` 指定。只把当前所需的配置和密钥挂到容器中，授权码或令牌用单独单行纯文本文件，避免通过环境变量、日志或聊天传递。通知只含节点代号、卡号、现象和门槛。SSH 返回含设备、进程的临时摘要标识和指标，仍按内部数据管理。进程名、参数、PID、账号和 IP 不进入告警正文。

## 如何理解提醒

| 观察对象 | 初始规则 | 可以得出的结论 |
| --- | --- | --- |
| 单个计算进程 | 在同一卡上每次采样均占至少 4096 MiB，观察满 30 分钟，进程平均 SM ≤ 3% | 计算活动偏低，值得核查 |
| 整张卡 | 总显存达到同一门槛，平均整卡利用率 ≤ 3%，没有更具体的进程告警 | 该卡需要核查，不能指定用户 |
| Linux 停止状态 | 同一进程连续至少 5 分钟的采样均为大写 T，占用至少 4096 MiB | 采样时处于信号停止状态。小写 t、睡眠或等待读盘都不按 T 处理 |

- 每隔约 30 秒发起一次拉取，低利用率窗口的有效读数至少占预期数及实际数的 80%。标准 30 分钟窗口含首尾 61 个读数，至少 49 个有效。最新利用率缺测时不新发低利用率提醒。停止状态不依赖利用率，5 分钟窗口也要求足够采样。识别进程会检查启动时间和宿主机身份，以免 PID 复用。相邻拉取间隔大于 60 秒、读取失败、显存跌破门槛或进程更换，会重新累计对应证据。没有有效数据时只记录未知。
- 这是独立抽样。短峰值可能被漏过，采集本身也有开销。每次请求会启动采样程序，在 NVML 可用时用第二次快照降低旧读数影响。GPUBK 的预约、占用时长和历史统计不参与判断。低计算量可能来自预加载、数据等待、调试或常驻推理，请在节点上人工核实。不会自动结束任务、释放预约或处罚用户。
- 同一节点同一轮合并提醒。条件持续满足只提醒一次，同节点 5 分钟内限发一次。发送失败后仅在条件仍成立时重试。重启、断线或条件解除后可重新触发，状态只在内存中。默认只有日志，需另行检查容器健康。没有为网络断线建立额外的外发告警。
- 修改常量时，节点和 NAS 使用相同脚本。测试命令为 `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_gpu_occupancy_alerts.py'`。测试使用合成样本和模拟传输，不会验证实际网络、设备或邮件送达。

相关资料可查阅 [OpenSSH 公钥限制](https://man.openbsd.org/sshd.8#AUTHORIZED_KEYS_FILE_FORMAT)、[SSH 主机校验选项](https://man.openbsd.org/ssh_config.5)、[Linux 进程状态](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html)、[Docker Compose 服务参数](https://docs.docker.com/reference/compose-file/services/)、[Python SMTP](https://docs.python.org/3/library/smtplib.html)、[ntfy 发布](https://docs.ntfy.sh/publish/) 和 [网页订阅](https://docs.ntfy.sh/subscribe/web/)。

#!/bin/sh
# 开机自启：萝卜杯视觉（C++ 版 + watch.sh 守护）
# 放在 /etc/init.d/S99rmvision，系统启动到 S99 时会带参数 "start" 调用
#
# 想临时禁止自启（比如要用 MaixVision 调试）：
#   touch /root/no_autostart
# 恢复：
#   rm /root/no_autostart

NAME=rmvision

case "$1" in
  start)
    if [ -f /root/no_autostart ]; then
      echo "$NAME: 跳过（存在 /root/no_autostart）"
      exit 0
    fi
    echo "Starting $NAME"
    cd /root/rm_vision_release || exit 1
    # watch.sh 会先停掉占摄像头的 launcher / maixvision_server，
    # 然后循环运行 rm_vision，崩了 2 秒后自动重启
    nohup ./watch.sh >/dev/null 2>&1 &
    ;;
  stop)
    killall watch.sh 2>/dev/null
    killall rm_vision 2>/dev/null
    ;;
  restart)
    "$0" stop
    sleep 2
    "$0" start
    ;;
  *)
    echo "用法: $0 start|stop|restart"
    ;;
esac

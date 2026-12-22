#!/bin/sh
# 视觉程序守护脚本：进程挂了自动重启。
# 启动前先停掉会抢摄像头的 launcher / MaixVision 服务，
# 否则相机 VB pool 抢不到，程序会 SIGABRT。
killall launcher_daemon 2>/dev/null
killall maixvision_server 2>/dev/null
sleep 2

cd /root/rm_vision_release || exit 1
export LD_LIBRARY_PATH=./dl_lib

while true; do
  ./rm_vision >> /root/rv_cpp.log 2>&1
  code=$?
  echo "[watch] rm_vision 退出（code $code），2 秒后重启" >> /root/rv_cpp.log
  sleep 2
done

#!/usr/bin/env bash
# 重新生成 MAVLink v2.0 C 头文件 (当前 third_party/mavlink 已生成并提交, 一般无需重跑)
# 需要: pymavlink (pip install pymavlink)
# 用法: bash scripts/generate_mavlink.sh
set -e

MAVLINK_XML="/home/yl/my_project/gazebo-apm/third_party/ardupilot/modules/mavlink/message_definitions/v1.0/ardupilotmega.xml"
OUT_DIR="$(dirname "$0")/../third_party"

# 若 xml 路径不存在, 提示可改用 ardupilot 源码或在线定义
if [ ! -f "$MAVLINK_XML" ]; then
  echo "错误: 找不到 ardupilotmega.xml: $MAVLINK_XML"
  echo "请从 ArduPilot 源码 modules/mavlink/message_definitions/v1.0/ 提供该文件"
  exit 1
fi

mkdir -p "$OUT_DIR"
python3 "$(python3 -c 'import pymavlink,os;print(os.path.join(os.path.dirname(pymavlink.__file__),"generator","mavgen.py"))')" \
  --lang C --wire-protocol 2.0 --no-validate -o "$OUT_DIR" "$MAVLINK_XML"

echo "MAVLink v2.0 C 头已生成到 $OUT_DIR/mavlink"

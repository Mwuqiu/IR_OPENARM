# 迁移与重构任务

## 目标
把 /Users/wuqiu/Documents/IR_OpenArm（只读参考，永不修改）迁移到 /Users/wuqiu/IR_OpenArm，完成结构重构（src 布局、可安装包、ROS2-ready），并修复审查发现的安全/正确性问题。

## 约束
- 旧目录只读；logs（12GB）/downloads/.venv* 不迁移
- 包名保持 ir_openarm；entry points 命名 ir-openarm-*
- 每个逻辑修改一个原子 commit；最终全套 unittest 绿

## 阶段
1. ✅ 基线迁移 + git init（commit b41ef08，368 files）
2. 🔄 结构重构（executor 6e29726b 执行中）：src 布局、pyproject、paths.py、切断反向依赖、CLI 收编、去交互化、测试绿
3. ⬜ H1–H4 修复（见下方设计规范）
4. ⬜ 次级修正 + 文档收尾

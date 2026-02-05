# SnakeAI


## Description

训练一个简易的AI贪吃蛇模型, 在rk3566泰山派运行, 报这个项目放在rknn_model_zoo项目的examples文件夹下面

使用的工具是[airockchip/rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo/), 基础环境的[搭建文档](https://github.com/airockchip/rknn-toolkit2/tree/master/doc), 我使用Ubuntu22.04的虚拟机 + miniconda搭建

参考的[yolov5手册](https://github.com/airockchip/rknn_model_zoo/tree/main/examples/yolov5)


## 模型获取

我是使用的B站另一个up的模型代码改编, [开源地址](https://github.com/xccds/snake_AI), 模型相关的可以查看这个up的教学视频


## 模型格式转换

*Usage:*

```shell
cd python
python convert.py <pt_model> <TARGET_PLATFORM>

# such as: 
python convert.py ../model/model.pt rk3566
# output model will be saved as ../model/model.rknn
```

*Description:*

- `<pt_model>`: 你训练出来的模型, 模型转换为TorchScript格式
- `<TARGET_PLATFORM>`: 使用的开发板的芯片, 我使用的是rk3566

转换的相关函数文档是[这一篇](https://github.com/airockchip/rknn-toolkit2/blob/master/doc/03_Rockchip_RKNPU_API_Reference_RKNN_Toolkit2_V2.3.2_CN.pdf)

## Python Demo

*Usage:*

```shell
cd python
# Inference with PyTorch model or ONNX model, 测试pt模型的效果, 并打印
python test_pytorch_real.py <pt_model>
```

## Linux Demo

#### Compile and Build

*usage*

```shell
# go back to the rknn_model_zoo root directory
cd ../../

# if GCC_COMPILER not found while building, please set GCC_COMPILER path
# 我直接写死在CMake文件里面了
export GCC_COMPILER=<GCC_COMPILER_PATH>

./build-linux.sh -t <TARGET_PLATFORM> -a <ARCH> -d snake

# such as 
./build-linux.sh -t rk3566 -a aarch64 -d snake
```

*Description:*

- `<GCC_COMPILER_PATH>`: Specified as GCC_COMPILER path.
  - For RV1106, RV1103, GCC_COMPILER version is `arm-rockchip830-linux-uclibcgnueabihf`
    ```sh
    export GCC_COMPILER=~/opt/arm-rockchip830-linux-uclibcgnueabihf/bin/arm-rockchip830-linux-uclibcgnueabihf
    ```
- `<TARGET_PLATFORM>` : Specify NPU platform name. Support Platform refer [here](#2-current-support-platform).
- `<ARCH>`: Specify device system architecture. To query device architecture, refer to the following command: 
  
  ```shell
  # Query architecture. For Linux, ['aarch64' or 'armhf'] should shown in log.
  adb shell cat /proc/version
  ```

#### Push demo files to device

- 我使用的scp命令传输文件, 虚拟机和开发板不在一个网段

```shell
# 下载文件
scp -r jiao@192.168.48.139:/home/jiao/rv-ai/rknn_model_zoo/install/rk356x_linux_aarch64/rknn_snake_demo .
# 发送到板子
scp -r .\rknn_snake_demo\ jiao@192.168.31.104:/home/jiao
```

#### Run demo

```sh
adb shell
cd /home/jiao/rknn_snake_demo

export LD_LIBRARY_PATH=./lib
chmod +x ./rknn_snake_pipe_demo
nohup ./rknn_snake_pipe_demo ./model/model.rknn &
```

- RV1106/1103 LD_LIBRARY_PATH must specify as the absolute path. Such as 

  ```sh
  export LD_LIBRARY_PATH=/userdata/rknn_yolov5_demo/lib
  ```


## Expected Results



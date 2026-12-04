# �̶��汾Դ�����

���ڣ�2026-12-04���������Ѷ�ȡ�Ĺ���Դ������ʷ��¼�����Ƿ������ֳ���顣

## SBA-Net

�ֿ⣺https://github.com/sanwiches/SBA-Net

���ߣ�`ef0a10717683a2781c04c575b3ef1fd894b10829`��Git tree��`5c06a1bf7b79e3d0ab8f959ce8306a3d19197777`��

| �ļ� | Git blob SHA | �Ѻ�ʵ��Ϊ |
| --- | --- | --- |
| `core/train/make_cam.py` | `0e63de11ce51ee128b8eaf5b366ed405cb1028ac` | CAM �������������ͨ�����ֵ��һ������� keys/cam/high_res/is_background�������������� |
| `core/train/make_boundary_label.py` | `59ee2e37475952b7562d2112914df01c263bc2cb` | ˫��ֵ��CRF����� conf�������Զ�����ӳ�䣬��󴰿�ͳ�����ɱ߽��ǩ |
| `core/data/data_loader_fetch2.py` | `3582ec2f2369a9eee624bc59cc38b7f57434ec51` | CAM �����Ϊ 17 ά��train.txt ��ͼ�� ID ���룻������鳤��/ά�ȼ�鲻�ܶ���֤��˳����ȷ |
| `core/data/data_loader_fetch4.py` | `d4d491934cbce346dd604aba1bffe1e61dfc491b` | ͨ�� SBANET_BOUNDARY_DIR ��ȡ�߽��ǩ��Ϳѻ 1/2 ת��Ϊǰ��/������Ч�ල |
| `core/train/trainer_SSBANet.py` | `053c017966b5a5ea13ad95029c1f6c34ce248d62` | 0/50 �ල�Ǳ߽磻100/150 �ල�߽磻200 �������⼸�ֱ߽�ල���� |
| `tools/run_full_prep_s_eor_normfix_tf030.py` | `e99ea0698f3242af738f432ad6d9633c974b999c` | ǰ/������ֵ .30/.07������ 13��theta_scale .30��theta_diff .10��Ӳ����� GeleNet ·���� GPU 1 |
| `tools/run_boundary_s_eor_tf030.py` | `08d8ca53ff972434618d18a357a56102bdb05438` | �������� CAM��ֻ���ɱ߽磻Ҳ�о� GeleNet ·�� |

��ǩ�ռ����ֿ���

| �׶� | ��ֵ | ���� |
| --- | --- | --- |
| ԭʼͿѻ | 1 / 2 | ǰ�� / �������ӣ�����ԭʼֵ���ֳ�ͳ�ƣ����ܽ��ɴ����ƶ�ȫ����ֵ�� |
| conf | 0 / 1 / 255 | ���� / ����ǰ�� / ��ȷ�� |
| boundary_label | 0 / 50 / 100 / 150 / 200 | �����ڲ� / ǰ���ڲ� / ǰ������߽� / ǰ�������߽� / ���� |
| NAMLab region id | ÿ���ڲ����������� | û��ǰ��/�������壻��ͬ���ͬһ��Ų�����ͬһ���� |

������ conf �£�ԭ����ĵڶ���ǰ��������ͨ��Ϊ�㣬��Ӧ�� 100 ������Ŀ������Ϊ׷�����ֱ�����ȫ����Ϊ���ɡ�С��Ƭ�Ľ��ȴ�ӡ���� `len(databin)//20` ������գ�ʵ�鹤���봦���������޸Ķ�����ߡ�

��ʷ�鵵 `run_artifacts.json` ��¼������Ȩ�� 258996591 �ֽڣ�SHA256 `a34fe231b8bc792898086b50c381f58d7c12f3a2824726b02167fc32a7986515`����ʽָ���ļ� SHA256 `b705a7b484f03bf1d8b4df0398878d5d0d6b7f58b4c9e7df48b99d5c86c8fafb`�����ڷ��������º˶Դ�������ʵ�ʹ�ϣ��

## NAMLab �ٷ�ʵ��

�ֿ⣺https://github.com/YunpingZheng/NAMLab

���ģ�Zheng, Yang, Sarem, *Hierarchical Image Segmentation Based on Nonsymmetry and Anti-Packing Pattern Representation Model*, IEEE TIP 30:2408�C2421, 2021��DOI https://doi.org/10.1109/TIP.2021.3052359 ������ժҪ��https://pubmed.ncbi.nlm.nih.gov/33493116/ ���Ѷ�ժҪ��IEEE ҳ�浱ǰ����ֱ�Ӷ�ȡȫ�ģ�����δ��ɹ�ʽ����˶ԡ�

�̶��ύ `3da543a35dfedc09afc43d2ae1338a133d41790a`��`NAMLab.zip`��173045 �ֽڣ�Git blob `9f13454398805e64d32c1cb75de37d4c9178ba07`��ʵ������ SHA256 `106075db498a8e318d798a8a1de80306bac2504992a5d07aca8dcb5bcb41113f`��Դ����������ϴ�����ʵ����ͨ Git�����̶� URL �͹�ϣȡ�ء�

�Ѷ� Linux `run_demo.cpp`��`run_dataset.cpp`��`CMakeLists.txt`��`NAM.cpp`��`NAM.h`��`scanning.cpp`��`removeRemnant.cpp`��`mergence.cpp` �� `convertToMat.h` ����ز��֡�

1. �㷨�ȹ��� Lab �������𲽺ϲ����ٷ�Ĭ�� Lab ��Դ D50������Ϊ OpenCV ͼ�񣬲��ܽ��� Normalize ����������ֱ�ӽ��� NAMLab��
2. `saveHir=60` ���Ʊ���ʱ���������ż������ܽ�ƾ���������֤ÿ��ͼǡ���� 60 �ŷ�������ѵ� k ��Ӳ����Ϊ�̶��߶ȡ�
3. `scanning.cpp:241-255` �������𲽼��ٹ����б�������������Ŵ� 1 ��ʼ��`removeRemnant.cpp:32-39` Ҳ���������������ʵ�����������ظ�����Ƕ�׼����Ͳ㼶��
4. `convertToMat.h:19-22,29-40` ���򱣴�Ϊ MATLAB `segs` cell array��ÿ�� cell Ϊ double ���Ͷ�ά�����š�����֮��ͨ���Ӵֵ�ϸ����������ʵ����������Ƕ�׹�ϵ��֤������ RGB ͼ��CAM �������ǩ��
5. **�Ƿ���ͼ����**��`convertToMat.h:25-36` ʹ�� M=rows��N=cols��ȴѭ�� j<N��i<M ������ map(j,i)��д temp[i*M+j]������ͼ���ڸ�������⣻�Ƿ���ͼ����Խ����ա����÷ǶԳƱ�ǲ�����״/���꣬����Ӧ������¼���������ȽϷ��β����������ֹ�ڶ�ȡ��äĿת��/�������ڸ����⡣
6. `run_demo.cpp:63-67` �Ĵ������Ŀ¼��ʵ��д��·����������Ŀ¼/����Ŀ¼��������װ��������ʽָ��ʵ�������������ԭʼ����Ŀ¼д Output�����Ⱥ˶� `run_dataset` ����ʽ���·����ʧ�ܼ�⡣
7. �ٷ� CMake ���� OpenCV �� MATLAB��ʹ�� C++14��CMake >=3.15����ǰ����ֻ��Դ����ƣ�δȷ�Ϸ��������뻷��������Ϊ�������л���ʽ����֤���������һ�²���¼��������������Ĭ��Ϊ�ٷ�ԭ�档

## �д�ȷ��

�������������͵� `exp/namlab-region-20261204` / `c59c76820485c408c436e3f88d805ec53f7e4d34`�����Ķ��� `EXPERIMENT_PLAN.md`��`STATE_AUDIT.md`��`region_additive.json` ����Դ���ļ���������ȷ��ԭ saliency loss ������������ල������ֱ�ӵ������� CAM/Boundary ���ɲ���졣���ֲ�Ӧ����Ȩ�ػ�㼶ѡ����򣻸�Ŀ¼���֧���������ĵ�ָ�� GeleNet �ļ������򴫲�ʵ�֣����ں��� P1 �����к˲飬���ĵ��е���ʷ��֤������������Ự��Դ���顣

�������Ƿ�������һ�� NAMLab������Դ/�ύ/����/���������ȫ�ĵĺϲ���߶ȶ��壬�Լ�������ṹ�� CAM ��Ӧ/����߽�ල�ľ�����򡣵�ǰֻ�̶��ӿ����������������ṩδ����֤�� CAM ��ֵ�ںϹ�ʽ��Ҳ������ NAMLab �ܸ��Ƶ�ǰ�����

# NAMLab ʵ��׼������

��Щ����ֻ��Ҫ Python 3.8+ �� Git��������ѵ�����롢PyTorch ������ģ�顣

`audit_server.py` Ĭ��ֻ���������硢��� JSON�������������ļ���������ѵ����

```bash
python3 -B tools/namlab/audit_server.py /home/data2/XintongHu/SBA-Net
```

����˶Դ�Ȩ�� SHA256 ʱ�� `--hash-artifacts`�����ļ�Ĭ��ֻ��������ԡ���С����ʷ��ϣ��������ʷֵð�䱾�μ���ֵ�������ӡ�ʵ�� Git ��������֧/Զ�̡�Դ�� SHA256���붳��汾���ֽڱȽϡ�Ӳ����·�������Ժ�����ͬ��Ŀ¼�����뱨�档���治֤��Ǩ����ɣ������������ݡ�������ʵ��������ڡ�

`create_sibling.py` Ĭ��ֻԤ�ݣ�

```bash
python3 -B tools/namlab/create_sibling.py \
  --base /home/data2/XintongHu/SBA-Net \
  --destination /home/data2/XintongHu/SBA-Net-NAMLab-CAM \
  --expected-base-head <�����������������HEAD>
```

ֻ���ֳ��˲���ɺ�׷�� `--experiment-commit <GitHub�Ѻ�ʵ������ʵ���ύ> --apply`��Ŀ������ǲ����ڵ�ͬ��Ŀ¼��·�����ڡ������ӡ�Ƕ�ײֿ����� HEAD �仯��ֹͣ���� clone ���Ը��� GitHub ��ʵ���֧�������ƻ���δ�ύ�ļ������޸Ļ��߷�֧/�ݴ������������������ӡ����պ˶�ʵ���ύ���������ȹ�ϵ�����Դ��һ���ԣ��Լ�����״̬δ�䡣

ʧ��ʱ������Ŀ¼����飬���Զ�ɾ�����ԡ����紫��/clone ����������²���Ŀ¼�����ܰѸ�Ŀ¼��Ϊ������ɡ���������������д�����ʱ��ǰ��״̬�����ܼ�⵽�����Ķ������Զ��ع������ļ���

���ذ�ȫ��֤��

```bash
python3 -B -m unittest discover -s tests -p test_namlab_preflight.py -v
```

�����м������������滻Ϊ��ʵ�������ֱ���ճ�ִ�С��������������ټ������� `docs/experiments/namlab/PLAN.md`��

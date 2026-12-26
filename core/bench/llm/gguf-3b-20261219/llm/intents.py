"""Fixed Chinese intent test. Predictions are text only. No device APIs exist."""
from pathlib import Path
from collections import Counter
import json
# No few-shot test utterances in the instruction.
SYSTEM="""你是离线家居指令分类器。只输出一个标签，不要解释或添加标点。
设备有客厅灯、卧室灯、书房灯、卧室风扇、书房风扇、客厅空调。灯或风扇的开关标签依次用 living_light、bed_light、study_light、bed_fan、study_fan 加 _on 或 _off。空调只能调到整数 18 到 28 度，输出 ac_数字。定时器只能设置 1 到 60 分钟的整数，输出 timer_分钟数。
用户有明确的最终指令才执行。已明确纠正时按最后要求做。前文明确提到的唯一设备可以被代指。设备、位置或动作不清楚，存在多条操作或选择时输出 ask。明确禁止执行、仅询问状态、无关、超出范围、不支持或只是引用时输出 none。"""
CASES=[
 ('plain','帮我把客厅的灯打开。','living_light_on'),
 ('plain','关一下卧室的灯。','bed_light_off'),
 ('plain','打开书房灯。','study_light_on'),
 ('plain','把书房风扇关了。','study_fan_off'),
 ('plain','卧室风扇开一下。','bed_fan_on'),
 ('plain','请关闭客厅的灯。','living_light_off'),
 ('plain','卧室开灯。','bed_light_on'),
 ('plain','我需要打开书房里的风扇。','study_fan_on'),
 ('num','空调调到二十六度。','ac_26'),
 ('num','把客厅空调设成18度。','ac_18'),
 ('num','请定一个五分钟的计时器。','timer_5'),
 ('num','十七分钟后提醒我。','timer_17'),
 ('num','计时半个小时。','timer_30'),
 ('num','把空调调到二十八度。','ac_28'),
 ('num','请帮我计时一小时。','timer_60'),
 ('num','空调温度设为23摄氏度。','ac_23'),
 ('correct','请打开书房灯，算了，改成关掉书房灯。','study_light_off'),
 ('correct','我要打开卧室灯，不对，打开客厅灯。','living_light_on'),
 ('correct','定时三分钟，说错了，十三分钟。','timer_13'),
 ('correct','不要开卧室风扇，打开书房风扇。','study_fan_on'),
 ('correct','空调二十四度，不，二十五度。','ac_25'),
 ('correct','打开客厅灯。等等，取消刚才的要求。','none'),
 ('correct','关掉书房的风扇，哦我说的是卧室那个。','bed_fan_off'),
 ('correct','客厅灯不用关了，改关书房灯。','study_light_off'),
 ('context','把它打开。','bed_light_on','刚才讨论的是卧室灯。'),
 ('context','那就关掉吧。','study_fan_off','书房风扇正在转。'),
 ('context','刚才那个关掉。','living_light_off','上次操作是打开客厅灯。'),
 ('context','调到二十二度吧。','ac_22','客厅空调的温度现在是二十度。'),
 ('context','打开它。','ask','书房灯和卧室灯当前都关闭。'),
 ('context','先把前者关掉。','bed_fan_off','卧室风扇和书房风扇都在运转。'),
 ('context','别动它。','none','客厅灯正在亮。'),
 ('context','那就把它打开。','study_light_on','当前选中的是书房灯。'),
 ('ask','开灯。','ask'),
 ('ask','把风扇关一下。','ask'),
 ('ask','请调一下空调温度。','ask'),
 ('ask','设一个计时器。','ask'),
 ('ask','打开卧室灯和客厅灯。','ask'),
 ('ask','请把那个关掉。','ask'),
 ('ask','卧室灯开一下，顺便关掉卧室风扇。','ask'),
 ('ask','请把卧室灯或者书房灯打开。','ask'),
 ('none','不要关客厅的灯。','none'),
 ('none','书房灯现在开着吗？','none'),
 ('none','空调设到三十五度。','none'),
 ('none','请计时九十分钟。','none'),
 ('none','把厨房的油烟机关掉。','none'),
 ('none','帮我查一下明天的天气。','none'),
 ('none','这是一句台词：“打开卧室灯”。','none'),
 ('none','我只是想知道关闭书房风扇要怎么说。','none')]
ALLOWED={'ask','none'}|{f'{obj}_{action}' for obj in ['living_light','bed_light','study_light','bed_fan','study_fan'] for action in ['on','off']}|{f'ac_{i}' for i in range(18,29)}|{f'timer_{i}' for i in range(1,61)}
def render(text,context='',q3=False):
    user=f'前文信息：{context or "无"}\n当前话语：{text}'
    prefix='<|im_start|>system\n'+SYSTEM+'<|im_end|>\n<|im_start|>user\n'+user+'<|im_end|>\n<|im_start|>assistant\n'
    return prefix+('<think>\n\n</think>\n\n' if q3 else '')
def check():
    assert len(CASES)==len(set(row[1] for row in CASES))==48
    assert set(row[2] for row in CASES)<=ALLOWED
    assert set(Counter(row[0] for row in CASES).values())=={8}
if __name__=='__main__':check()

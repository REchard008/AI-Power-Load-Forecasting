"""从 Figshare v1 月表重建中国住户小时样本。仅此离线步骤需要 openpyxl。"""
import csv
import hashlib
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook

DATA = Path(__file__).resolve().parents[1] / 'data'
ARCHIVE = DATA / 'raw' / 'Chinese_Household_Smart_Meter_Dataset.zip'
OUTPUT = DATA / 'processed' / 'china_hourly.csv'
HOUSEHOLDS = ('T002_U036', 'T007_U021', 'T007_U029')
START = date(2025, 6, 1)
END = date(2026, 6, 1)


def read_month(archive, area, month, readings):
    file_name = f'{area}_{month}_raw_active_power_96cols.xlsx'
    member = f'{ARCHIVE.stem}/{area}/monthly_power_data/{file_name}'
    book = load_workbook(BytesIO(archive.read(member)), read_only=True, data_only=True)
    try:
        rows = book.active.values
        fields = next(rows)
        expected = tuple(f'P_{h:02}_{m:02}' for h in range(24) for m in (0, 15, 30, 45))
        if fields[:5] != ('area_id', 'user_id', 'date', 'label', 'valid_points') or fields[5:] != expected:
            raise ValueError(f'{file_name} 列名或顺序与 v1 不同')
        for code, user, day, label, valid, *values in rows:
            if user not in readings:
                continue
            if code != area or not user.startswith(area + '_') or label != 0:
                raise ValueError(f'{user} 的台区或用户类别异常')
            day = date.fromisoformat(day) if isinstance(day, str) else day.date()
            if day.strftime('%Y_%m') != month or day in readings[user]:
                raise ValueError(f'{user} 日期异常或重复 {day}')
            # 三户原始采样均在整点。每小时其余三个空字段不能计入缺失率。
            hours = values[::4]
            if any(v is not None for i, v in enumerate(values) if i % 4):
                raise ValueError(f'{user} {day} 存在非整点读数，请重新检查采样方式')
            if sum(v is not None for v in hours) != valid:
                raise ValueError(f'{user} {day} 有效点计数不符')
            readings[user][day] = hours
    finally:
        book.close()


def main():
    with ARCHIVE.open('rb') as source:
        if hashlib.file_digest(source, 'md5').hexdigest() != '3e4b40416552357d62cd06b77939375b':
            raise ValueError('请检查 Figshare v1 压缩包版本和下载完整性')
    readings = {user: {} for user in HOUSEHOLDS}
    days = [START + timedelta(days=i) for i in range((END - START).days)]
    with ZipFile(ARCHIVE) as archive:
        for area in sorted({user.split('_')[0] for user in HOUSEHOLDS}):
            for month in sorted({day.strftime('%Y_%m') for day in days}):
                read_month(archive, area, month, readings)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('w', encoding='utf-8', newline='') as target:
        writer = csv.writer(target, lineterminator='\n')
        writer.writerow(('datetime', *HOUSEHOLDS))
        for day in days:
            for hour in range(24):
                row = [readings[user].get(day, [None] * 24)[hour] for user in HOUSEHOLDS]
                writer.writerow([f'{day} {hour:02}:00:00', *row])
    print(f'已生成 {OUTPUT}，共 {len(days) * 24} 个整点')


if __name__ == '__main__':
    main()

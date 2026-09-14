from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional
import uuid

from common.interfaces.base_agent import BaseCompressionAgent
from common.utils.cache_file_cache import invalidate_cache_tree, load_cache_json
from common.utils.cache_integrity import verify_cache_integrity
from industries.general.prompts import general_lead_capture_channel_prompt
from industries.automotive.prompts import automotive_core_selling_points_prompt
from industries.automotive.agents.script_knowledge import (
    AutomotiveScriptKnowledgeExtractor,
    KNOWLEDGE_SCHEMA_VERSION,
    RUNTIME_PROJECTION_VERSION,
    SCRIPT_KNOWLEDGE_MODEL,
    SCRIPT_KNOWLEDGE_PROMPT_VERSION,
)
from industries.real_estate.agents.CompressionAgent import (
    CompressionAgent as RealEstateCompressionAgent,
)
from industries.automotive.vehicle_catalog import (
    VEHICLE_CATALOG_KEY,
    build_vehicle_catalog_payload,
)


class CompressionAgent(RealEstateCompressionAgent, BaseCompressionAgent):
    """
    汽车行业的压缩代理。

    逻辑与地产行业一致，额外支持车型配置库。
    """

    _MARKETING_EXTRACTION_MODEL = "deepseek-v4-pro"
    _MARKETING_EXTRACTION_MIN_ITEMS = 0
    _DEFAULT_MODEL_NAME = "通用/全系车型"
    _CAR_SPECS_DESCRIPTION_KEY = "car_specs_description"
    # 配置库分组别名：新入参里 base_info 与 basic 含义一致，统一按 basic 处理。
    _CAR_SPECS_SECTION_ALIASES = {"base_info": "basic"}
    # 详细配置输出顺序，注释为每个分组对应的中文业务名称。
    _CAR_SPECS_SECTION_ORDER = (
        "basic",  # 基本信息
        "body",  # 车身
        "engine",  # 发动机
        "motor",  # 电动机
        "battery",  # 电池/充电
        "gearbox",  # 变速箱
        "wheel_brake",  # 车轮/制动
        "safety",  # 主动安全
        "passive_safety",  # 被动安全
        "driving_assist",  # 辅助/操控配置
        "exterior",  # 外部配置
        "interior",  # 内部配置
        "smart_connect",  # 智能互联
        "entertainment",  # 影音娱乐
        "ac_fridge",  # 空调/冰箱
        "intelligence",  # 智能化配置
        "spec",  # 概要信息（含颜色等）
    )
    # 根据产品要求，以下大类当前在缓存文案中整段忽略。
    _CAR_SPECS_DISABLED_SECTIONS = {
        "chassis",  # 底盘/转向
        "comfort",  # 舒适/防盗配置
        "seat",  # 座椅配置
        "lighting",  # 灯光配置
        "glass_mirror",  # 玻璃/后视镜
    }
    # 按分组做字段白名单过滤；字段后的中文注释与配置库表头一一对应。
    _CAR_SPECS_SECTION_FIELD_WHITELIST = {
        "smart_connect": {  # 智能互联
            "center_screen_size",  # 中控屏尺寸(英寸)
        },
        "intelligence": {  # 智能化配置
            "driving_assist_chip",  # 辅助驾驶芯片
            "driving_assist_chip_computing",  # 辅助驾驶芯片算力(TOPS)
            "car_intelligent_chip",  # 车载智能芯片
            "ultrasonic_radar",  # 超声波雷达数量(个)
            "millimeter_wave_radar",  # 毫米波雷达数量(个)
            "laser_radar",  # 激光雷达数量(个)
        },
        "spec": {  # 概要信息
            "color",  # 颜色
        },
    }
    # 完整分组 key 到中文名的映射，用于输出详细配置标题。
    _CAR_SPECS_SECTION_LABELS = {
        "ac_fridge": "空调/冰箱",
        "base_info": "基本信息",
        "basic": "基本信息",
        "battery": "电池/充电",
        "body": "车身",
        "chassis": "底盘/转向",
        "comfort": "舒适/防盗配置",
        "driving_assist": "辅助/操控配置",
        "engine": "发动机",
        "entertainment": "影音娱乐",
        "exterior": "外部配置",
        "gearbox": "变速箱",
        "glass_mirror": "玻璃/后视镜",
        "intelligence": "智能化配置",
        "interior": "内部配置",
        "lighting": "灯光配置",
        "motor": "电动机",
        "passive_safety": "被动安全",
        "safety": "主动安全",
        "seat": "座椅配置",
        "smart_connect": "智能互联",
        "spec": "概要信息",
        "wheel_brake": "车轮/制动",
    }
    # 字段 key 到中文名的映射，用于把配置库字段转成可读文案。
    _CAR_SPECS_CONTEXT_FIELD_LABELS = {
        "basic": {
            "official_price": "官方指导价",
            "sub_brand_name": "厂商",
            "jb": "级别",
            "fuel_form": "能源类型",
            "market_time": "上市时间",
            "engine_description": "发动机",
            "electric_description": "电动机",
            "recharge_mileage": "纯电续航里程(km)工信部",
            "nedc_recharge_mileage": "纯电续航里程(km)NEDC",
            "wltc_recharge_mileage": "纯电续航里程(km)WLTC",
            "cltc_recharge_mileage": "纯电续航里程(km)CLTC",
            "combined_cruising_range": "综合续航里程(km)工信部",
            "combined_cruising_range_wltc": "综合续航里程(km)WLTC",
            "combined_cruising_range_nedc": "综合续航里程(km)NEDC",
            "high_voltage_fast_charging_platform": "高压快充平台",
            "high_voltage_fast_charging_platform_400": "400V高压快充平台",
            "battery_charge_time": "充电时间",
            "fast_charge_electricity": "快充电量(%)",
            "energy_elect_max_power": "最大功率(kW)",
            "engine_max_power_horsepower": "发动机最大功率(kW)",
            "electric_max_power": "电动机最大功率(kW)",
            "energy_elect_max_torque": "最大扭矩(N·m)",
            "engine_max_torque": "发动机最大扭矩(N·m)",
            "electric_max_torque": "电动机最大扭矩(N·m)",
            "gearbox_description": "变速箱",
            "length_width_height": "长x宽x高(mm)",
            "car_body_struct": "车身结构",
            "max_speed": "最高车速(km/h)",
            "accerate_time_50": "官方0—50Km/h加速时间(s)",
            "acceleration_time": "官方百公里加速时间(s)",
            "fuel_comprehensive": "NEDC综合油耗(L/100km)",
            "wltc_fuel_comprehensive": "WLTC综合油耗(L/100km)",
            "power_consumption": "百公里耗电量(kWh/100km)",
            "e_energy_equivalent_fuel_consumption": "电能当量燃料消耗量(L/100km)",
            "state_of_charge_fuel_consumption": "最低荷电状态燃料消耗量(L/100km)工信部",
            "wltc_state_of_charge_fuel_consumption": "最低荷电状态燃料消耗量(L/100km)WLTC",
            "period": "整车保修期限",
            "maintain_cost": "6万公里保养总成本预估",
        },
        "body": {
            "length": "长(mm)",
            "width": "宽(mm)",
            "height": "高(mm)",
            "wheelbase": "轴距(mm)",
            "front_track": "前轮距(mm)",
            "rear_track": "后轮距(mm)",
            "min_clearance": "最小离地间隙(mm)",
            "body_struct": "车身结构",
            "door_nums": "车门数(个)",
            "door_open_way": "车门开启方式",
            "seat_count": "座位数(个)",
            "curb_weight": "整备质量(kg)",
            "full_load_weight": "满载质量(kg)",
            "oil_tank_volume": "油箱容积(L)",
            "front_baggage_volume": "前部行李舱容积(L)",
            "baggage_volume": "行李舱容积(L)",
            "min_turning_radius": "最小转弯半径",
            "drag_coefficient": "风阻系数(Cd)",
        },
        "engine": {
            "engine_model": "发动机型号",
            "cylinder_volume_ml": "排量(mL)",
            "capacity_l": "排量(L)",
            "gas_form": "进气形式",
            "engine_layout_form": "发动机布局形式",
            "cylinder_arrangement": "气缸排列形式",
            "cylinder_nums": "气缸数(个)",
            "valves_per_cylinder_nums": "每缸气门数(个)",
            "compression_ratio_s": "压缩比",
            "air_supply": "配气机构",
            "engine_max_horsepower": "最大马力(Ps)",
            "engine_max_power": "最大功率(kW)",
            "max_engine_net_power": "最大净功率(kW)",
            "max_power_revolution": "最大功率转速(rpm)",
            "engine_max_torque": "最大扭矩(N·m)",
            "engine_max_torque_revolution": "最大扭矩转速(rpm)",
            "engine_unique_tech": "发动机特有技术",
            "fuel_form": "燃料形式",
            "fuel_label": "燃油标号",
            "oil_supply": "供油方式",
            "cylinder_head_material": "缸盖材料",
            "cylinder_material": "缸体材料",
            "environmental_standards": "环保标准",
        },
        "motor": {
            "electric_description": "电动机描述",
            "electric_type": "电机类型",
            "total_electric_power": "电动机总功率(kW)",
            "front_electric_max_horsepower": "电动机总马力(Ps)",
            "total_electric_torque": "电动机总扭矩(N·m)",
            "front_electric_max_power": "前电动机最大功率(kW)",
            "front_electric_max_torque": "前电动机最大扭矩(N·m)",
            "rear_electric_max_power": "后电动机最大功率(kW)",
            "rear_electric_max_torque": "后电动机最大扭矩(N·m)",
            "electric_system_power": "系统综合功率(kW)",
            "electric_system_torque": "系统综合扭矩(N·m)",
            "electric_drive_number": "驱动电机数",
            "electric_layout": "电机布局",
        },
        "battery": {
            "battery_type": "电池类型",
            "battery_brand": "电芯品牌",
            "battery_warranty": "电池组质保",
            "battery_capacity": "电池容量(kWh)",
            "battery_energy_density": "电池能量密度(Wh/kg)",
            "battery_charging_rate": "电池充电倍率",
            "battery_special_technology": "电池特色技术",
            "battery_charge": "电池充电",
            "battery_charge_time": "充电时间",
            "quick_charge_interface": "快充接口",
            "max_fast_charge_power": "最大快充功率(kW)",
            "quick_charge_position_v5": "快充接口位置",
            "slow_charge_position_v5": "慢充接口位置",
            "battery_temperature_management_system_heating": "电池加热系统",
            "battery_temperature_management_system_cooling": "电池冷却系统",
            "single_footboard_mode": "单踏板模式",
            "vtol_power_station": "VTOL移动电站功能",
            "max_external_discharge_power": "VTOL最大对外放电功率",
            "vtov_max_external_discharge_power": "VTOV最大对外放电功率",
        },
        "battery.battery_charge": {
            "battery_charge_time": "充电时间",
            "quick_charge_interface": "快充接口",
        },
        "gearbox": {
            "gearbox_description": "变速箱描述",
            "stalls": "挡位数",
            "gearbox_type": "变速箱类型",
        },
        "chassis": {
            "driver_form": "驱动方式",
            "fourwheel_drive_type": "四驱类型",
            "front_suspension_form": "前悬挂形式",
            "rear_suspension_form": "后悬挂形式",
            "power_steering_type": "转向类型",
            "car_body_structure": "车体结构",
        },
        "wheel_brake": {
            "front_brake_type": "前制动器类型",
            "rear_brake_type": "后制动器类型",
            "park_brake_type": "驻车制动类型",
            "front_tire_size": "前轮胎规格尺寸",
            "rear_tire_size": "后轮胎规格尺寸",
            "spare_tire_specification": "备胎规格",
            "spare_tire_placement": "备胎放置方式",
        },
        "safety": {
            "abs_anti_lock": "ABS防抱死",
            "brake_force": "制动力分配(EBD/CBC等)",
            "brake_assist": "刹车辅助(EBA/BA等)",
            "traction_control": "牵引力控制(TCS/ASR等)",
            "body_stability_system": "车身稳定系统(ESP/DSC等)",
            "car_warning_system": "主动安全预警系统",
            "lane_warning_system": "车道偏离预警",
            "front_collision_warning": "前方碰撞预警",
            "rear_traffic_warning": "后方碰撞预警",
            "reversing_warning_system": "倒车车侧预警",
            "dow_open_door_warning_system": "DOW开门预警",
            "forward_traffic_warning": "前方交通穿行预警",
            "forward_traffic_braking": "前方交通穿行制动",
            "active_brake": "主动刹车",
            "line_support": "并线辅助",
            "lane_keeping_assist": "车道保持辅助系统",
            "lane_center": "车道居中保持",
            "fatigue_driving_warning": "疲劳驾驶提示",
            "active_dms_fatigue_detection": "主动式DMS疲劳检测",
            "vital_signs_detection": "车内生命体征检测",
            "road_traffic_sign_recognition": "道路交通标识识别",
            "signal_recognition": "信号灯识别",
            "night_vision_system": "夜视系统",
        },
        "passive_safety": {
            "main_vice_airbag": "前排安全气囊",
            "main_airbag": "主驾驶位",
            "vice_airbag": "副驾驶位",
            "front_rear_airbag": "侧安全气囊",
            "front_airbag": "前排",
            "side_air_curtain": "侧安全气帘",
            "main_vice_knee_airbag": "前排膝部气囊",
            "main_knee_airbag": "主驾驶位膝部气囊",
            "front_near_center_airbag": "中央安全气囊",
            "front_center_airbag": "前排中央安全气囊",
            "seat_belt_prompted": "安全带未系提示",
            "tire_pressure_system": "胎压监测系统",
            "child_seat_interface": "儿童座椅接口(ISOFIX)",
            "passive_pedestrian_protection": "被动行人保护",
            "explosion_tire": "安全轮胎",
        },
        "driving_assist": {
            "parking_radar": "驻车雷达",
            "front_parking_radar": "前驻车雷达",
            "rear_parking_radar": "后驻车雷达",
            "forward_car_departure_reminder": "前车驶离提醒",
            "narrow_road_assistance": "窄路辅助",
            "driving_assistant_camera": "驾驶辅助影像",
            "reversing_camera": "倒车影像",
            "fade_zone_camera": "车侧盲区影像",
            "panoramic_camera": "360°全景影像",
            "driving_assist_image": "透明影像",
            "cruise_system": "巡航系统",
            "cruise": "定速巡航",
            "adaptive_cruise": "自适应巡航",
            "full_speed_adaptive_cruise": "全速自适应巡航",
            "auto_road_change": "自动变道辅助",
            "auto_road_out_in": "匝道自动驶出（入）",
            "navigation_assisted_driving": "导航辅助驾驶",
            "automatic_drive_level": "辅助驾驶级别",
            "auto_park_entry": "自动泊车入位",
            "track_reverse": "循迹倒车",
            "memory_parking": "记忆泊车",
            "automated_valet_parking": "自动代客泊车",
            "auto_park": "自动驻车(AUTOHOLD)",
            "uphill_support": "上坡辅助(HAC)",
            "steep_slope": "陡坡缓降(HDC)",
            "engine_sas_tech": "发动机启停技术",
            "variable_suspension": "可变悬挂调节",
            "air_suspension": "空气悬挂",
            "air_suspension_v2": "空气悬挂类型",
            "electromagnetic_induct_suspension": "电磁感应悬挂",
            "variable_steer_system": "可变转向比系统",
            "front_slip_method": "前桥限滑方式",
            "rear_slip_method": "后桥限滑方式",
            "central_differential_lock": "中央差速器锁止功能",
            "four_wd_low": "低速四驱",
            "overall_turn": "整体主动转向系统",
            "drive_mode": "驾驶模式选择",
            "brake_energy_regeneration": "制动能量回收系统",
            "comfortable_braking": "舒适制动",
            "low_speed_driving_warning": "低速行车警示音",
        },
        "exterior": {
            "skylight_type": "天窗类型",
            "panoramic_sunshade": "全景天幕遮阳帘",
            "light_sensing_canopy": "智能调光天幕",
            "roof_racks": "车顶行李架",
            "sports_appearance_kit": "运动外观套件",
            "electric_spoiler": "电动扰流板",
            "active_closed_inlet_grid": "主动闭合式进气格栅",
            "alloy_wheel": "铝合金轮毂",
            "side_footrest": "车侧脚踏板",
            "frameless_design_door": "无框设计车门",
            "hidden_door_handle": "隐藏式门把手",
            "drag_hook": "拖挂钩",
        },
        "interior": {
            "steer_wheel_material": "方向盘材质",
            "steer_wheel_adjustment": "方向盘调节",
            "elec_steer_wheel_adjustment": "方向盘电动调节",
            "steer_wheel_functional": "方向盘功能",
            "multifunction_steer_wheel": "多功能控制",
            "steer_wheel_memory": "方向盘记忆",
            "steer_wheel_heating": "方向盘加热",
            "gear_shift_mode": "换挡形式",
            "lcd_dashboard_type": "液晶仪表样式",
            "lcd_dashboard_size": "液晶仪表尺寸(英寸)",
            "lcd_dashboard_resolution": "液晶仪表分辨率",
            "lcd_dashboard_ppi": "液晶仪表屏幕像素密度(PPI)",
        },
        "comfort": {
            "electric_door": "电动吸合门",
            "electric_back_door": "电动后尾门",
            "inductive_back_door": "感应式后尾门",
            "electric_back_door_memory": "电动后尾门位置记忆",
            "engine_anti_theft": "发动机电子防盗",
            "central_locking_car": "车内中控锁",
            "remote_key": "遥控钥匙类型",
            "keyless_entry": "无钥匙进入",
            "keyless_start": "无钥匙启动",
            "engine_remote_start": "远程启动",
            "remote_control_move": "遥控移动车辆",
            "car_call": "车辆召唤功能",
            "header_display_system": "抬头显示系统(HUD)",
            "hud_size": "HUD投影尺寸(英寸)",
            "built_in_tachograph": "内置行车记录仪",
            "original_etc": "原厂ETC",
            "active_noise_reduction": "主动降噪",
            "mobile_wireless_charging": "手机无线充电",
            "wireless_charging_max_power": "手机无线充电最大功率(W)",
            "power_outlet": "110V/220V/230V电源插座",
            "baggage_12v_power_outlet": "行李舱12V电源接口",
        },
        "seat": {
            "seat_material": "座椅材质",
            "seat_cork_style": "座椅皮质风格",
            "sport_style_seat": "运动风格座椅",
            "layout_seat": "座椅布局",
            "second_independent_seat": "第二排独立座椅",
            "third_row_seat_count": "第三排座椅",
            "seat_electrical_adjustment": "座椅电动调节",
            "main_drive_seat_adjustment": "主驾驶位",
            "vice_drive_seat_adjustment": "副驾驶位",
            "second_row_seat_electrical_adjustment": "第二排",
            "stowable_third_row_seats": "下沉式后排座椅收折",
            "main_drive_whole_adjustment": "主驾座椅整体调节",
            "main_drive_back_and_forth_adjustment": "主驾前后移动",
            "main_drive_backrest_adjustment": "主驾靠背角度",
            "main_drive_height_adjustment": "主驾高低调节",
            "main_drive_part_adjustment": "主驾座椅局部调节",
            "main_drive_pillow_adjustment": "主驾头枕调节",
            "main_drive_waist_adjustment": "主驾腰部调节",
            "vice_drive_whole_adjustment": "副驾座椅整体调节",
            "vice_drive_back_and_forth_adjustment": "副驾前后移动",
            "vice_drive_height_adjustment": "副驾高低调节",
            "vice_drive_backrest_adjustment": "副驾靠背角度",
            "vice_drive_part_adjustment": "副驾座椅局部调节",
            "vice_drive_pillow_adjustment": "副驾头枕调节",
            "vice_drive_waist_adjustment": "副驾腰部调节",
            "vice_drive_leg_adjustment": "副驾腿托调节",
            "second_seat_control_functional": "第二排座椅整体调节",
            "second_row_seat_back_and_forth_adjustment": "第二排前后移动",
            "second_row_seat_backrest_adjustment": "第二排靠背角度调节",
            "second_local_seat": "第二排座椅局部调节",
            "second_row_seat_lumbar_adjustment": "第二排腰部调节",
            "front_seat_functional": "前排座椅功能",
            "front_seat_heating_1": "前排座椅加热",
            "front_seat_ventilation_1": "前排座椅通风",
            "front_seat_massage_1": "前排座椅按摩",
            "front_seat_memory_2": "前排座椅记忆(主驾驶)",
            "rear_seat_functional": "第二排座椅功能",
            "rear_seat_heating": "第二排座椅加热",
            "rear_seat_massage": "第二排座椅按摩",
            "third_seat_functional": "第三排座椅功能",
            "co_pilot_rear_adjustable_button": "老板键",
            "centre_armrest": "前/后扶手",
            "front_armrest": "前排扶手",
            "back_armrest": "后排扶手",
            "rear_cup_holder": "后排杯架",
            "hot_cold_cup_holder": "可加热/制冷杯架",
            "second_row_seat_down_ratio": "后排座椅放倒比例",
            "rear_seat_electric_down": "后排座椅电动放倒",
            "second_row_small_desktop": "第二排小桌板",
        },
        "smart_connect": {
            "center_screen_size": "中控屏尺寸(英寸)",
            "center_console_screen_material": "中控屏幕材质",
            "center_screen_resolution": "中控台彩色屏幕分辨率",
            "center_screen_ppi": "中控台彩色屏幕像素密度(PPI)",
            "center_down_screen_size": "中控下屏幕尺寸(英寸)",
            "center_down_screen_resolution": "中控下屏幕分辨率",
            "center_down_screen_ppi": "中控下屏幕像素密度(PPI)",
            "vice_screen_size": "副驾驶屏幕尺寸(英寸)",
            "vice_screen_resolution": "副驾驶屏幕分辨率",
            "vice_screen_ppi": "副驾驶屏幕像素密度(PPI)",
            "gps": "卫星导航系统",
            "ar_reality_navigation": "AR实景导航",
            "navigation_system": "导航路况信息展示",
            "map_brand": "地图品牌",
            "position_service": "道路救援服务",
            "bluetooth_and_car_phone": "蓝牙/车载电话",
            "mobile_system": "手机互联映射",
            "car_networking": "车联网",
            "data_network": "4G/5G网络",
            "ota_upgrade": "OTA升级",
            "facial_recognition": "面部识别",
            "fingerprint_recognition": "指纹识别",
            "voiceprint_recognition": "声纹识别",
            "emotion_recognition": "情绪识别",
            "speech_recognition_system": "语音识别控制系统",
            "voice_wake_up_free": "语音免唤醒功能",
            "voice_wake_up_recognition": "语音分区域唤醒识别功能",
            "voice_recognition": "连续性语音识别",
            "visible_to_say": "可见即可说",
            "voice_wake_up_word": "语音助手唤醒词",
            "gesture_control_system": "手势控制功能",
            "wifi": "Wi-Fi热点",
            "multi_finger_screen_control": "多指飞屏操控",
            "app_store": "应用商店",
        },
        "entertainment": {
            "multimedia_interface": "多媒体接口",
            "usb_typec_interface_count": "USB/Type-C接口数量",
            "usb_typec_interface_max_charging_power": "USB/Type-C最大充电功率",
            "car_tv": "车载电视",
            "rear_lcd_screen": "后排液晶屏",
            "rear_screen_size_inches": "后排屏幕尺寸(英寸)",
            "voice_simulate": "模拟声浪",
            "karaoke": "K歌功能",
            "sound_brand": "音响品牌",
            "speaker": "扬声器数量(个)",
            "sound_system_layout": "音响布局",
            "amplifier_max_output_power_watt": "功放最大输出功率(W)",
            "seat_speakers": "座椅扬声器（头枕/肩部）",
            "rear_touch_control_system": "后排多媒体控制",
            "app_store": "应用商店",
        },
        "entertainment.usb_typec_interface_count": {
            "front_usb_typec_interface_count_": "前排",
            "rear_usb_typec_interface_count_": "后排",
        },
        "lighting": {
            "low_headlamp_type": "近光灯",
            "high_headlamp_type": "远光灯",
            "daytime_light": "日间行车灯",
            "adaptive_light": "自适应远近光",
            "auto_headlamp": "自动大灯",
            "steer_assist_light": "转向辅助灯",
            "front_fog_light": "前雾灯",
            "headlamp_follow_up": "大灯随动转向(AFS)",
            "headlight_height_adjustment": "大灯高度调节",
            "headlight_clean_function": "大灯清洗功能",
            "interior_light": "车内氛围灯",
            "active_ambient_light": "主动式环境氛围灯",
            "light_special_function": "灯光特色功能",
            "light_projection_technology": "灯光投影技术",
            "headlamp_delay_off": "大灯延时关闭",
            "headlamp_rain_fog_mode": "前大灯雨雾模式",
        },
        "glass_mirror": {
            "electric_window": "电动车窗",
            "front_electric_window": "前排电动车窗",
            "rear_electric_window": "后排电动车窗",
            "window_one_key_lift": "车窗一键升降",
            "window_anti_clip_function": "车窗防夹手功能",
            "exter_mirror_functional": "外后视镜功能",
            "exter_mirror_elec_adjustment": "电动调节",
            "external_mirror_heat": "加热",
            "outside_mirror_electric_folding": "电动折叠",
            "outside_mirror_memory": "记忆",
            "external_mirror_auto_flip": "倒车自动下翻",
            "external_mirror_auto_fold": "锁车自动折叠",
            "exter_mirror_auto_prev_glare": "自动防眩目",
            "inside_mirror_functional": "内后视镜功能",
            "inside_mirror_auto_anti_glare": "自动防眩目",
            "stream_media_inside_mirror": "流媒体内后视镜",
            "car_window_sunshade_mirror": "车内化妆镜",
            "backside_privacy_glass": "后排隐私玻璃",
            "window_sunshade": "车内遮阳帘",
            "rain_induction_wiper": "雨量感应式雨刷",
            "rear_wiper": "后雨刷",
            "rear_window_open_method": "后窗玻璃开启",
            "multilayer_soundproof_glass": "多层隔音玻璃",
            "front_windshield_electric_heating": "前风挡电加热",
            "heated_nozzle": "可加热喷水嘴",
        },
        "ac_fridge": {
            "air_control_model": "空调控制方式",
            "rear_independent_air_conditioning": "后排独立空调",
            "rear_exhaust": "后排出风口",
            "temperature_partition_control": "温度分区控制",
            "car_purifier": "车载空气净化器",
            "pm25_filtrating_equipment": "车内PM2.5过滤装置",
            "negative_ion_generator": "负离子发生器",
            "car_fragrance_device": "车内香氛装置",
            "aqs_air_quality_management_system": "AQS空气质量管理系统",
            "car_refrigerator": "车载冰箱",
            "car_fridge_feature": "车载冰箱功能",
        },
        "intelligence": {
            "driving_assist_op_system": "辅助驾驶操作系统",
            "driving_assist_chip": "辅助驾驶芯片",
            "driving_assist_chip_computing": "辅助驾驶芯片算力(TOPS)",
            "car_intelligent_system": "车载智能系统",
            "car_intelligent_chip": "车载智能芯片",
            "car_system_memory": "车机系统内存(GB)",
            "car_system_storage": "车机系统存储(GB)",
            "mobile_remote_control": "手机App远程控制",
            "heat_pump_management_system": "热泵管理系统",
            "max_detection_distance_forward": "前向最大探测距离(m)",
            "camera_count": "车外摄像头数量(个)",
            "outer_camera_pixel": "车外摄像头像素",
            "incar_camera_count": "车内摄像头数量(个)",
            "inner_camera_pixel": "车内摄像头像素",
            "ultrasonic_radar": "超声波雷达数量(个)",
            "millimeter_wave_radar": "毫米波雷达数量(个)",
            "laser_radar": "激光雷达数量(个)",
            "laser_radar_brand": "激光雷达品牌",
            "laser_radar_ray_nums": "激光雷达线数(线)",
            "laser_radar_point_cloud_nums": "激光雷达点云数量(万/秒)",
            "high_precision_position_system": "亚米级高精定位系统",
            "high_precision_map": "高精度地图",
            "sentinel_mode": "哨兵（千里眼）模式",
            "v2x_communication": "V2X通讯",
            "user_custom_pkg": "定制选装",
        },
        "spec": {
            "brand_country": "品牌国家",
            "factory": "厂商",
            "level": "级别",
            "sub_level": "级别",
            "energy_type": "能源类型",
            "release_time": "上市时间",
            "range": "续航里程(km)",
            "factory_guide_price": "厂商指导价",
            "gearbox_type": "变速箱类型",
            "car_body_struct": "车身结构",
            "seat_count": "座位数(个)",
            "color": "颜色",
            "year": "年款",
            "spec_name": "车型名称",
        },
    }
    _CAR_SPECS_ROOT_FIELD_LABELS = {
        "preferential_policy": "优惠政策",
        "subsidy_policy": "补贴政策",
        "replacement_policy": "置换补贴",
        "finance_policy": "金融政策",
        "warranty_policy": "质保政策",
        "delivery_time": "提车周期",
        "selling_points": "销售卖点",
        "additional_policy": "其他政策",
    }
    _CAR_SPECS_IGNORED_KEYS = {
        "org_id",
        "car_brand_id",
        "car_series_id",
        "car_spec_id",
        "car_factory_id",
        "series_id",
        "spec_id",
        "created_at",
        "modified_at",
        "url",
    }
    _CAR_SPECS_PRICE_FIELDS = {
        "factory_guide_lowest_price",
        "factory_guide_highest_price",
        "custom_lowest_price",
        "custom_highest_price",
        "factory_guide_price",
    }
    _CAR_SPECS_DATE_FIELDS = {"market_time", "release_time"}
    # 官方指导价字段（跨 basic/spec 分组与车型根节点）：有自定义价时不再送入模型，
    # 避免主模型回答"裸车/落地价"时在自定义价与官方指导价之间摇摆（§5.3 自定义价优先）。
    _OFFICIAL_GUIDE_PRICE_FIELDS = {"official_price", "factory_guide_price"}

    def __init__(self, model: str = "my-openai-model-gpt-5.1", cache_root: str = ".cache"):
        """
        初始化汽车行业压缩代理。

        继承地产行业压缩代理的基础能力，并复用其缓存、增量构建等核心逻辑。

        Args:
            model: 大模型名称，默认为 "my-openai-model-gpt-5.1"。
            cache_root: 缓存根目录路径，默认为 ".cache"，用于存储营销资产提取结果。
        """
        super().__init__(model=model, cache_root=cache_root)

    def _supports_selling_points(self) -> bool:
        """
        判断当前代理是否支持卖点提取功能。

        汽车行业当前不启用独立的卖点提取流程，统一走营销资产增量提取链路。

        Returns:
            bool: 始终返回 False。
        """
        return False

    def _get_core_selling_points_prompt(self) -> str:
        """
        获取核心卖点提取的提示词模板。

        返回汽车行业专用的核心卖点提示词，用于指导大模型从营销文本中
        按汽车核心价值维度（用车场景、动力与续航等）提取结构化卖点信息。

        Returns:
            str: 汽车行业核心卖点提示词字符串。
        """
        return automotive_core_selling_points_prompt

    def _get_capital_retention_hook_prompt(self) -> str:
        """
        获取留资钩子提取的提示词模板。

        汽车行业当前不启用留资钩子功能，返回空字符串。

        Returns:
            str: 始终返回空字符串。
        """
        return ""

    def _get_lead_capture_channel_prompt(self) -> str:
        """
        获取留资渠道提取的提示词模板。

        返回通用行业的留资渠道提示词，用于识别营销内容中引导用户留资的方式
        （如扫码、表单、企微等）。

        Returns:
            str: 通用留资渠道提示词字符串。
        """
        return general_lead_capture_channel_prompt

    async def _extract_core_selling_points_from_text(self, source_text: str, *, scope_id: Optional[str] = None) -> Dict[str, Any]:
        """
        汽车行业 sell_point 提取链路：
        - 调用营销资产大模型；
        - 输出大模型原始返回日志；
        - 解析并标准化为汽车车型维度结构。
        """
        if not source_text:
            return self._normalize_selling_points({})
        prompt = self._get_core_selling_points_prompt()
        if not (isinstance(prompt, str) and prompt.strip()):
            return self._normalize_selling_points({})

        content = await self._call_marketing_model(system_prompt=prompt, user_prompt=source_text)
        logger = logging.getLogger(__name__)
        logger.info(
            "[汽车营销资产提取][sell_point] 大模型完整返回（解析前），chars=%s, raw=%s",
            len(content) if isinstance(content, str) else 0,
            content,
        )
        self._log_sell_point_construct_cache(
            scope_id,
            f"汽车大模型完整返回（解析前），chars={len(content) if isinstance(content, str) else 0}, preview={self._log_preview(content)}",
        )

        parsed = self._parse_json_object(content)
        logger.info(
            "[汽车营销资产提取][sell_point] 大模型返回 JSON 解析结果，parsed_ok=%s, preview=%s",
            bool(parsed),
            self._log_preview(parsed),
        )
        self._log_sell_point_construct_cache(
            scope_id,
            f"汽车大模型返回 JSON 解析结果，parsed_ok={bool(parsed)}, preview={self._log_preview(parsed)}",
        )
        if not parsed:
            normalized = self._normalize_selling_points({})
            normalized.update(
                {
                    "version": 1,
                    "ok": False,
                    "error": "invalid_json",
                    "raw": content,
                    "meta": {"model": self._get_marketing_extraction_model()},
                }
            )
            return normalized

        normalized = self._normalize_selling_points(parsed)
        logger.info(
            "[汽车营销资产提取][sell_point] 标准化后结果，point_count=%s, preview=%s",
            len(self._selling_point_texts(normalized)),
            self._log_preview(normalized),
        )
        self._log_sell_point_construct_cache(
            scope_id,
            f"汽车标准化后结果，point_count={len(self._selling_point_texts(normalized))}, preview={self._log_preview(normalized)}",
        )
        normalized.update(
            {
                "version": 1,
                "ok": True,
                "meta": {"model": self._get_marketing_extraction_model()},
            }
        )
        return normalized

    async def _extract_core_selling_points(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        从载荷中提取核心卖点数据。

        委托父类（地产行业压缩代理）的卖点提取逻辑进行处理。
        汽车行业与地产行业在卖点提取流程上保持一致，复用增量缓存机制。

        Args:
            payload: 包含营销素材数据的字典载荷。

        Returns:
            Dict[str, Any]: 提取后的核心卖点结构化数据。
        """
        return await super()._extract_core_selling_points(payload)

    async def _extract_marketing_assets_with_delta(
        self,
        *,
        existing_raw,
        next_raw,
        existing_trace=None,
        next_trace=None,
        existing_sell_point,
        existing_capital_retention_hook,
        existing_lead_capture_channel=None,
        section_extract_cache=None,
        section_cache_index=None,
        return_timing=False,
        force_rebuild=False,
        scope_id=None,
    ):
        """
        基于增量差异提取营销资产数据（卖点、留资钩子、留资渠道）。

        对比已有数据（existing_raw）与新增数据（next_raw），仅当追踪信息（trace）
        表明内容发生变化时才重新调用大模型提取营销资产，避免重复计算。
        委托父类实现具体的增量比对与提取逻辑。

        Args:
            existing_raw: 已有的原始营销素材数据。
            next_raw: 新增的原始营销素材数据。
            existing_trace: 已有的追踪信息（如内容哈希），用于判断内容是否变更。
            next_trace: 新增的追踪信息。
            existing_sell_point: 已有的卖点提取结果。
            existing_capital_retention_hook: 已有的留资钩子提取结果。
            existing_lead_capture_channel: 已有的留资渠道提取结果。
            section_extract_cache: 分段提取缓存字典，用于增量构建时复用已有分段结果。
            section_cache_index: 分段缓存索引，标识当前处理的分段位置。
            return_timing: 是否在返回结果中包含各阶段耗时统计信息。
            force_rebuild: 是否强制全量重建缓存，忽略增量判断。
            scope_id: 业务范围标识，用于日志追踪与缓存隔离。

        Returns:
            营销资产提取结果，包含卖点、留资钩子、留资渠道等结构化数据。
        """
        return await super()._extract_marketing_assets_with_delta(
            existing_raw=existing_raw,
            next_raw=next_raw,
            existing_trace=existing_trace,
            next_trace=next_trace,
            existing_sell_point=existing_sell_point,
            existing_capital_retention_hook=existing_capital_retention_hook,
            existing_lead_capture_channel=existing_lead_capture_channel,
            section_extract_cache=section_extract_cache,
            section_cache_index=section_cache_index,
            return_timing=return_timing,
            force_rebuild=force_rebuild,
            scope_id=scope_id,
        )

    def _should_refresh_marketing_assets(self, *, existing_trace, next_trace, sell_point_path, capital_retention_hook_path, lead_capture_channel_path=None):
        """
        判断是否需要刷新营销资产缓存。

        通过对比追踪信息（trace）判断营销内容是否发生变更，决定是否需要重新提取
        卖点、留资钩子等营销资产。委托父类进行判断，汽车行业当前不做额外强制刷新。

        Args:
            existing_trace: 已有的追踪信息（如内容哈希值）。
            next_trace: 新的追踪信息。
            sell_point_path: 卖点缓存文件的路径。
            capital_retention_hook_path: 留资钩子缓存文件的路径。
            lead_capture_channel_path: 留资渠道缓存文件的路径，可选。

        Returns:
            bool: True 表示需要刷新缓存，False 表示缓存仍然有效无需重新提取。
        """
        should_refresh = super()._should_refresh_marketing_assets(
            existing_trace=existing_trace,
            next_trace=next_trace,
            sell_point_path=sell_point_path,
            capital_retention_hook_path=capital_retention_hook_path,
            lead_capture_channel_path=lead_capture_channel_path,
        )
        if should_refresh:
            return True
        return False

    @staticmethod
    def _automotive_dimension_subkeys() -> Dict[str, tuple[str, ...]]:
        """
        返回汽车行业卖点维度及其子分类的映射关系。

        定义了汽车行业卖点评估的核心维度，以及每个维度下对应的细分子分类。
        用于卖点数据的标准化归类与结构化输出。

        维度及子分类：
        - 用车场景：乘坐空间、座椅舒适度、储物与后备箱
        - 动力与续航：电车续航、燃油经济性、操控与性能
        - 智能配置：智能座舱/车机、辅助驾驶 (智驾)、自动泊车
        - 购车成本：预算与金融、置换需求、性价比
        - 安全与防护：电池安全、主动安全配置、被动安全防护、车身结构
        - 用车成本：保养费用、质保政策、能耗成本
        - 外观与内饰：外观配色、风格个性化定制、内饰质感、外观设计
        - 售后与服务：售后网点覆盖、免费维保政策、道路救援、增值服务
        - 品牌背书：品牌资历与厂家身份、技术研发实力、市场口碑与用户规模

        Returns:
            Dict[str, tuple[str, ...]]: 维度名称到子分类元组的映射字典。
        """
        return {
            "用车场景": ("乘坐空间", "座椅舒适度", "储物与后备箱"),
            "动力与续航": ("电车续航", "燃油经济性", "操控与性能"),
            "智能配置": ("智能座舱/车机", "辅助驾驶 (智驾)", "自动泊车"),
            "购车成本": ("预算与金融", "置换需求", "性价比"),
            "安全与防护": ("电池安全", "主动安全配置", "被动安全防护", "车身结构"),
            "用车成本": ("保养费用", "质保政策", "能耗成本"),
            "外观与内饰": ("外观配色", "风格个性化定制", "内饰质感", "外观设计"),
            "售后与服务": ("售后网点覆盖", "免费维保政策", "道路救援", "增值服务"),
            "品牌背书": ("品牌资历与厂家身份", "技术研发实力", "市场口碑与用户规模"),
        }

    def _normalize_selling_points(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        将大模型返回的卖点数据标准化为汽车行业统一格式。

        处理流程：
        1. 解析大模型返回的多种可能格式：按车型维度嵌套、按价值维度平铺、按卖点列表等。
        2. 将卖点按汽车核心价值维度（用车场景、动力与续航等）及其子分类进行自动归类。
        3. 通过关键词匹配智能分类无法识别的维度/子分类，覆盖常见的别名与变体。
        4. 去重并输出标准化的结构化结果。

        支持的输入格式包括：
        - {"result": {"车型名": {"维度": {"子分类": [卖点]}}}}
        - {"result": {"维度": {"子分类": [卖点]}}}
        - {"result": [{"model": "车型", "category": "维度", "point": "卖点"}, ...]}
        - {"points": [{"model": "车型", "category": "维度", "point": "卖点"}, ...]}
        - {"models": [{"model": "车型", "result": {...}}, ...]}
        - 以及旧版兼容格式等。

        Args:
            data: 大模型返回的原始卖点数据字典，可能包含多种格式的嵌套结构。

        Returns:
            Dict[str, Any]: 标准化后的卖点数据，包含：
                - result: 按 {车型: {维度: {子分类: [卖点文本列表]}}} 组织的结构化数据。
                - points: 兼容旧版格式的扁平化卖点列表，每项包含 id、model、category、
                  sub_category、point、level 字段。
        """
        dimension_subkeys = self._automotive_dimension_subkeys()
        dimension_keys = tuple(dimension_subkeys.keys())
        subkey_to_dimension = {
            subkey: dim
            for dim, subkeys in dimension_subkeys.items()
            for subkey in subkeys
        }
        default_subkey = {
            "用车场景": "乘坐空间",
            "动力与续航": "操控与性能",
            "智能配置": "智能座舱/车机",
            "购车成本": "预算与金融",
            "安全与防护": "主动安全配置",
            "用车成本": "保养费用",
            "外观与内饰": "内饰质感",
            "售后与服务": "增值服务",
            "品牌背书": "品牌资历与厂家身份",
        }
        dimension_alias = {
            "设计价值": "外观与内饰",
            "性能价值": "动力与续航",
            "智能价值": "智能配置",
            "智能与科技": "智能配置",
            "空间价值": "用车场景",
            "空间与家用": "用车场景",
            "安全价值": "安全与防护",
            "品牌服务": "售后与服务",
        }
        subkey_alias = {
            "外观造型": "外观设计",
            "配色方案": "外观配色",
            "加速能力": "操控与性能",
            "底盘素质": "操控与性能",
            "续航达成率": "电车续航",
            "能耗表现": "能耗成本",
            "智能驾驶辅助": "辅助驾驶 (智驾)",
            "辅助驾驶（智驾）": "辅助驾驶 (智驾)",
            "智能座舱交互": "智能座舱/车机",
            "储物灵活性": "储物与后备箱",
            "车身结构": "车身结构",
            "电池安全": "电池安全",
            "主动安全配置": "主动安全配置",
            "质保政策": "质保政策",
            "车主权益": "增值服务",
            "充电/补能网络": "增值服务",
            "设计内饰材质": "内饰质感",
            "设计与内饰材质": "内饰质感",
            "品牌历史": "品牌资历与厂家身份",
            "厂家身份": "品牌资历与厂家身份",
            "技术实力": "技术研发实力",
            "研发实力": "技术研发实力",
            "用户规模": "市场口碑与用户规模",
            "市场口碑": "市场口碑与用户规模",
        }
        by_model: Dict[str, Dict[str, Dict[str, List[str]]]] = {}

        # 创建一个空的维度映射结构，所有维度和子分类初始化为空列表
        def _empty_dimension_map() -> Dict[str, Dict[str, List[str]]]:
            return {
                dim: {sub: [] for sub in subs}
                for dim, subs in dimension_subkeys.items()
            }

        # 清洗车型名称，过滤掉占位符和无意义的值
        def _clean_model_name(value: Any) -> str:
            text = str(value or "").strip()
            if not text or text in {"车型名称", "车型名称1", "车型名称2", "model"}:
                return ""
            return text

        # 确保车型在 by_model 中存在对应的维度映射，不存在则创建
        def _ensure_model(model_name: Any) -> str:
            normalized_model = _clean_model_name(model_name) or self._DEFAULT_MODEL_NAME
            if normalized_model not in by_model:
                by_model[normalized_model] = _empty_dimension_map()
            return normalized_model

        # 标准化子分类名称，通过别名映射和关键词分类
        def _normalize_subkey(dim: str, subkey: str, point_text: str) -> str:
            raw_subkey = str(subkey or "").strip()
            if raw_subkey in subkey_alias:
                raw_subkey = subkey_alias[raw_subkey]
            if raw_subkey in dimension_subkeys.get(dim, ()):
                return raw_subkey
            return _classify_subkey(dim, raw_subkey, point_text)

        # 向指定车型、维度、子分类下追加卖点文本（自动去重）
        def _append_unique(model_name: Any, dim: str, subkey: str, value: Any) -> None:
            if dim not in dimension_subkeys:
                return
            text = str(value or "").strip()
            if not text:
                return
            normalized_model = _ensure_model(model_name)
            normalized_subkey = _normalize_subkey(dim, subkey, text) or default_subkey.get(dim, "")
            if normalized_subkey not in by_model[normalized_model][dim]:
                by_model[normalized_model][dim][normalized_subkey] = []
            bucket = by_model[normalized_model][dim][normalized_subkey]
            if text not in bucket:
                bucket.append(text)

        # 根据分类文本和卖点内容，通过关键词匹配自动归类到核心价值维度之一
        def _classify_dimension(category_text: str, point_text: str) -> str:
            raw_category = str(category_text or "").strip()
            if raw_category in dimension_keys:
                return raw_category
            if raw_category in subkey_alias:
                raw_category = subkey_alias[raw_category]
            if raw_category in subkey_to_dimension:
                return subkey_to_dimension[raw_category]
            if raw_category == "品牌服务":
                if any(key in point_text for key in ("质保", "保养", "电费", "油费", "能耗")):
                    return "用车成本"
                return "售后与服务"
            if raw_category in dimension_alias:
                return dimension_alias[raw_category]

            text = f"{raw_category} {point_text}"
            if any(
                key in text
                for key in (
                    "保养",
                    "维保费用",
                    "维修",
                    "质保",
                    "电费",
                    "油费",
                    "能耗成本",
                    "用车成本",
                )
            ):
                return "用车成本"
            if any(
                key in text
                for key in (
                    "售后",
                    "网点",
                    "服务站",
                    "门店覆盖",
                    "免费维保",
                    "道路救援",
                    "增值服务",
                    "车主权益",
                    "补能网络",
                    "充电网络",
                )
            ):
                return "售后与服务"
            if any(
                key in text
                for key in (
                    "预算",
                    "首付",
                    "月供",
                    "金融",
                    "贷款",
                    "免息",
                    "分期",
                    "落地价",
                    "购车成本",
                    "性价比",
                    "划算",
                    "值不值",
                    "同价位",
                    "物超所值",
                    "买贵",
                    "置换",
                    "增换购",
                    "补贴",
                )
            ):
                return "购车成本"
            if any(
                key in text
                for key in (
                    "空间",
                    "乘坐",
                    "腿部",
                    "头部",
                    "后排",
                    "前排",
                    "二排",
                    "三排",
                    "六座",
                    "家用",
                    "座椅",
                    "后备箱",
                    "储物",
                    "收纳",
                    "婴儿车",
                    "行李箱",
                    "用车场景",
                    "通勤",
                    "代步",
                    "长途",
                    "露营",
                    "搬家",
                    "自驾",
                    "带娃",
                    "接送",
                )
            ):
                return "用车场景"
            if any(
                key in text
                for key in (
                    "续航",
                    "充电",
                    "快充",
                    "慢充",
                    "纯电",
                    "增程",
                    "油耗",
                    "省油",
                    "燃油经济",
                    "操控",
                    "性能",
                    "动力",
                    "加速",
                    "扭矩",
                    "马力",
                    "底盘",
                    "悬挂",
                    "制动",
                )
            ):
                return "动力与续航"
            if any(
                key in text
                for key in (
                    "车机",
                    "座舱",
                    "语音",
                    "屏幕",
                    "导航",
                    "智能",
                    "智驾",
                    "辅助驾驶",
                    "领航",
                    "泊车",
                    "停车场",
                    "大模型",
                    "芯片",
                )
            ):
                return "智能配置"
            if any(
                key in text
                for key in (
                    "安全",
                    "电池",
                    "AEB",
                    "气囊",
                    "碰撞",
                    "车身",
                    "高强度",
                    "结构",
                    "防护",
                )
            ):
                return "安全与防护"
            if any(
                key in text
                for key in (
                    "外观",
                    "配色",
                    "颜色",
                    "内饰",
                    "材质",
                    "设计",
                    "颜值",
                    "风格",
                    "个性化",
                    "定制",
                )
            ):
                return "外观与内饰"
            if any(
                key in text
                for key in (
                    "品牌背书",
                    "官方",
                    "厂家",
                    "主机厂",
                    "成立",
                    "始于",
                    "老品牌",
                    "自主研发",
                    "技术立企",
                    "核心技术",
                    "用户规模",
                    "全球用户",
                    "销量",
                    "出口",
                    "口碑",
                    "市场认可",
                    "保有量",
                )
            ):
                return "品牌背书"
            return "用车场景"

        # 根据维度上下文和分类文本/卖点内容，通过关键词匹配自动归类到子分类
        def _classify_subkey(dim: str, category_text: str, point_text: str) -> str:
            raw_category = str(category_text or "").strip()
            if raw_category in dimension_subkeys.get(dim, ()):
                return raw_category
            if raw_category in subkey_alias:
                mapped = subkey_alias[raw_category]
                if mapped in dimension_subkeys.get(dim, ()):
                    return mapped

            text = f"{raw_category} {point_text}"
            if dim == "用车场景":
                if any(key in text for key in ("座椅", "通风", "加热", "按摩", "舒适")):
                    return "座椅舒适度"
                if any(key in text for key in ("后备箱", "储物", "收纳", "婴儿车", "行李箱")):
                    return "储物与后备箱"
                return "乘坐空间"
            if dim == "动力与续航":
                if any(key in text for key in ("续航", "快充", "慢充", "充电", "纯电", "增程")):
                    return "电车续航"
                if any(key in text for key in ("油耗", "省油", "燃油", "经济性")):
                    return "燃油经济性"
                return "操控与性能"
            if dim == "智能配置":
                if any(key in text for key in ("泊车", "停车场", "窄车位")):
                    return "自动泊车"
                if any(key in text for key in ("智驾", "辅助驾驶", "领航", "NOA", "AEB", "ACC", "LCC")):
                    return "辅助驾驶 (智驾)"
                return "智能座舱/车机"
            if dim == "购车成本":
                if any(key in text for key in ("置换", "增换购", "旧车", "补贴")):
                    return "置换需求"
                if any(key in text for key in ("性价比", "划算", "值不值", "同价位", "物超所值", "买贵")):
                    return "性价比"
                return "预算与金融"
            if dim == "安全与防护":
                if "电池" in text:
                    return "电池安全"
                if any(key in text for key in ("气囊", "碰撞", "儿童座椅", "被动安全", "防护")):
                    return "被动安全防护"
                if any(key in text for key in ("车身", "高强度", "结构", "笼式", "铠甲")):
                    return "车身结构"
                return "主动安全配置"
            if dim == "用车成本":
                if "质保" in text:
                    return "质保政策"
                if any(key in text for key in ("能耗", "电费", "油费", "补能成本")):
                    return "能耗成本"
                return "保养费用"
            if dim == "外观与内饰":
                if any(key in text for key in ("颜色", "配色", "色系")):
                    return "外观配色"
                if any(key in text for key in ("风格", "个性化", "定制")):
                    return "风格个性化定制"
                if any(key in text for key in ("外观", "造型", "颜值", "前脸", "线条", "设计语言")):
                    return "外观设计"
                return "内饰质感"
            if dim == "售后与服务":
                if any(key in text for key in ("网点", "服务站", "门店", "覆盖")):
                    return "售后网点覆盖"
                if any(key in text for key in ("免费维保", "免费保养", "维保政策")):
                    return "免费维保政策"
                if "救援" in text:
                    return "道路救援"
                return "增值服务"
            if dim == "品牌背书":
                if any(key in text for key in ("技术", "研发", "技术立企", "核心技术", "专利", "平台", "架构")):
                    return "技术研发实力"
                if any(key in text for key in ("销量", "用户", "出口", "口碑", "市场", "保有量", "认可", "全球")):
                    return "市场口碑与用户规模"
                return "品牌资历与厂家身份"
            return default_subkey.get(dim, "")

        # 判断一个值是否为维度映射结构（字典的 key 包含维度名称或别名）
        def _is_dimension_map(value: Any) -> bool:
            if not isinstance(value, dict):
                return False
            return any(
                str(key or "").strip() in dimension_keys
                or str(key or "").strip() in dimension_alias
                for key in value.keys()
            )

        # 将维度下的值（字典或列表）追加到对应车型的维度映射中
        def _append_dimension_values(model_name: Any, dim: str, values: Any) -> None:
            if isinstance(values, dict):
                for subkey, sub_values in values.items():
                    if isinstance(sub_values, list):
                        for item in sub_values:
                            _append_unique(model_name, dim, str(subkey or ""), item)
                    else:
                        _append_unique(model_name, dim, str(subkey or ""), sub_values)
                return
            if isinstance(values, list):
                for item in values:
                    if isinstance(item, dict):
                        _append_point_item(model_name, item)
                    else:
                        text = str(item or "").strip()
                        if text:
                            _append_unique(model_name, dim, _classify_subkey(dim, "", text), text)
                return
            _append_unique(model_name, dim, "", values)

        # 将完整的维度映射字典中的所有维度和子分类追加到对应车型
        def _append_dimension_map(model_name: Any, values: Any) -> None:
            if not isinstance(values, dict):
                return
            for dim in dimension_keys:
                dim_values = values.get(dim)
                if dim_values is not None:
                    _append_dimension_values(model_name, dim, dim_values)
                    continue
                for alias, canonical_dim in dimension_alias.items():
                    if canonical_dim == dim and alias in values:
                        _append_dimension_values(model_name, dim, values.get(alias))
                        break

        # 从卖点条目中提取车型名称，支持多种字段名
        def _extract_model_from_item(item: Dict[str, Any], fallback_model: Any = "") -> str:
            for key in ("model", "car_model", "vehicle_model", "车型", "车型名称", "model_name"):
                model_name = _clean_model_name(item.get(key))
                if model_name:
                    return model_name
            return _clean_model_name(fallback_model)

        # 处理单个卖点条目，识别其格式并追加到对应维度和子分类
        def _append_point_item(default_model: Any, item: Any) -> None:
            if not isinstance(item, dict):
                text = str(item or "").strip()
                if not text:
                    return
                dim = _classify_dimension("", text)
                _append_unique(default_model, dim, _classify_subkey(dim, "", text), text)
                return

            model_name = _extract_model_from_item(item, default_model)
            result_value = item.get("result")
            if _is_dimension_map(result_value):
                _append_dimension_map(model_name, result_value)
                return

            point_text = str(
                item.get("point")
                or item.get("value")
                or item.get("text")
                or item.get("卖点")
                or ""
            ).strip()
            if not point_text:
                return

            category_text = str(
                item.get("category")
                or item.get("dimension")
                or item.get("一级价值分类")
                or ""
            ).strip()
            subkey_text = str(
                item.get("sub_category")
                or item.get("subkey")
                or item.get("细分价值点")
                or ""
            ).strip()
            dim = _classify_dimension(category_text or subkey_text, point_text)
            subkey = _classify_subkey(dim, subkey_text or category_text, point_text)
            _append_unique(model_name, dim, subkey, point_text)

        result_raw = data.get("result") if isinstance(data, dict) else None
        if isinstance(result_raw, dict):
            if _is_dimension_map(result_raw):
                _append_dimension_map(self._DEFAULT_MODEL_NAME, result_raw)
            else:
                for model_name, model_values in result_raw.items():
                    normalized_model = _clean_model_name(model_name) or self._DEFAULT_MODEL_NAME
                    if isinstance(model_values, dict):
                        nested_result = model_values.get("result")
                        if _is_dimension_map(nested_result):
                            _append_dimension_map(normalized_model, nested_result)
                        elif _is_dimension_map(model_values):
                            _append_dimension_map(normalized_model, model_values)
                        else:
                            _append_point_item(normalized_model, model_values)
                        continue
                    if isinstance(model_values, list):
                        for item in model_values:
                            _append_point_item(normalized_model, item)
                        continue
                    _append_point_item(normalized_model, model_values)

        if isinstance(result_raw, list):
            for item in result_raw:
                _append_point_item(self._DEFAULT_MODEL_NAME, item)

        if isinstance(data, dict):
            for dim in dimension_keys:
                values = data.get(dim)
                if values is not None:
                    _append_dimension_values(self._DEFAULT_MODEL_NAME, dim, values)

        points_raw = data.get("points") if isinstance(data, dict) else None
        if isinstance(points_raw, list):
            for item in points_raw:
                _append_point_item(self._DEFAULT_MODEL_NAME, item)

        models_raw = data.get("models") if isinstance(data, dict) else None
        if isinstance(models_raw, list):
            for item in models_raw:
                if isinstance(item, dict):
                    model_name = _extract_model_from_item(item)
                    nested_result = item.get("result") or item.get("selling_points")
                    if _is_dimension_map(nested_result):
                        _append_dimension_map(model_name, nested_result)
                    else:
                        _append_point_item(model_name, item)

        result_obj: Dict[str, Dict[str, Dict[str, List[str]]]] = {}
        for model_name, model_map in by_model.items():
            model_result: Dict[str, Dict[str, List[str]]] = {}
            for dim in dimension_keys:
                sub_map = model_map.get(dim, {})
                dim_result: Dict[str, List[str]] = {}
                ordered_subkeys = list(dimension_subkeys[dim]) + [
                    key for key in sub_map.keys() if key not in dimension_subkeys[dim]
                ]
                for subkey in ordered_subkeys:
                    values = sub_map.get(subkey)
                    dim_result[subkey] = values if isinstance(values, list) else []
                model_result[dim] = dim_result
            result_obj[model_name] = model_result

        compat_points: List[Dict[str, Any]] = []
        idx = 1
        for model_name, model_map in result_obj.items():
            for dim in dimension_keys:
                sub_map = model_map.get(dim, {})
                ordered_subkeys = list(dimension_subkeys[dim]) + [
                    key for key in sub_map.keys() if key not in dimension_subkeys[dim]
                ]
                for subkey in ordered_subkeys:
                    values = sub_map.get(subkey)
                    if not isinstance(values, list):
                        continue
                    for value in values:
                        text = str(value or "").strip()
                        if not text:
                            continue
                        compat_points.append(
                            {
                                "id": f"p{idx}",
                                "model": model_name,
                                "category": dim,
                                "sub_category": subkey,
                                "point": text,
                                "level": "核心卖点",
                            }
                        )
                        idx += 1

        return {
            "result": result_obj,
            "points": compat_points,
        }

    def _sanitize_sell_point_for_storage(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        清洗并规范化卖点数据，用于持久化存储。

        对卖点数据先进行标准化处理，再按维度子分类的固定顺序排列输出，
        去除空值和重复项，确保存储格式的一致性和可读性。
        同时附加卖点生成状态字段（generation_status、generation_point_count 等）。

        Args:
            data: 待清洗的卖点数据字典。

        Returns:
            Dict[str, Any]: 清洗后的卖点数据，包含：
                - result: 按固定顺序排列的标准化卖点结构。
                - 以及卖点生成状态相关字段。
        """
        normalized = self._normalize_selling_points(data if isinstance(data, dict) else {})
        result_obj = normalized.get("result")
        dimension_subkeys = self._automotive_dimension_subkeys()
        clean_result: Dict[str, Dict[str, Dict[str, List[str]]]] = {}
        if isinstance(result_obj, dict):
            for model_name, model_values in result_obj.items():
                clean_model: Dict[str, Dict[str, List[str]]] = {}
                has_model_values = False
                if not isinstance(model_values, dict):
                    continue
                for key, ordered_subkeys in dimension_subkeys.items():
                    values = model_values.get(key)
                    clean_dim: Dict[str, List[str]] = {}
                    if not isinstance(values, dict):
                        clean_model[key] = clean_dim
                        continue
                    subkey_order = list(ordered_subkeys) + [
                        subkey for subkey in values.keys() if subkey not in ordered_subkeys
                    ]
                    for subkey in subkey_order:
                        sub_values = values.get(subkey)
                        if not isinstance(sub_values, list):
                            continue
                        deduped: List[str] = []
                        for item in sub_values:
                            text = str(item or "").strip()
                            if text and text not in deduped:
                                deduped.append(text)
                        if deduped:
                            clean_dim[str(subkey)] = deduped
                            has_model_values = True
                    clean_model[key] = clean_dim
                if has_model_values:
                    clean_result[str(model_name)] = clean_model
        return {
            "result": clean_result,
            **self._build_sell_point_generation_fields(data),
        }

    def _selling_point_texts(self, data: Any) -> List[str]:
        """
        从卖点数据中提取所有卖点文本的扁平化列表。

        优先使用父类的提取逻辑；若父类返回空列表，则递归遍历 result 字段中
        所有嵌套的字符串值，收集并去重后返回。

        Args:
            data: 卖点数据，可以是字典、列表或其他类型。

        Returns:
            List[str]: 去重后的卖点文本列表。
        """
        texts = super()._selling_point_texts(data)
        if texts or not isinstance(data, dict):
            return texts

        result = data.get("result")
        collected: List[str] = []

        def _collect(value: Any) -> None:
            if isinstance(value, str):
                text = value.strip()
                if text:
                    collected.append(text)
                return
            if isinstance(value, list):
                for item in value:
                    _collect(item)
                return
            if isinstance(value, dict):
                for item in value.values():
                    _collect(item)

        _collect(result)
        return self._dedupe_text_list(collected)

    @staticmethod
    def _selling_points_cache_ok(path: Path) -> bool:
        """
        验证卖点缓存文件是否有效且数据完整。

        检查流程：
        1. 缓存文件是否存在且可解析为有效 JSON。
        2. 卖点数据的 ok 字段是否为 True。
        3. 维度-子分类结构是否符合汽车行业预期的格式（核心价值维度）。
        4. 各维度的子分类中是否至少有一个非空卖点列表。
        5. 兼容旧版 generation_status 字段的校验。

        Args:
            path: 卖点缓存文件的路径。

        Returns:
            bool: True 表示缓存有效可用，False 表示缓存无效需要重新生成。
        """
        try:
            data = load_cache_json(path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return False
        if not isinstance(data, dict) or data.get("ok") is False:
            return False
        result = data.get("result")
        if not isinstance(result, dict):
            return False

        dimension_subkeys = CompressionAgent._automotive_dimension_subkeys()
        dimension_keys = tuple(dimension_subkeys.keys())

        def _dimension_map_ok(value: Any) -> bool:
            if not isinstance(value, dict):
                return False
            for dim in dimension_keys:
                dim_values = value.get(dim)
                if not isinstance(dim_values, dict):
                    return False
                for sub_values in dim_values.values():
                    if not isinstance(sub_values, list):
                        return False
            return True

        status = str(data.get("generation_status") or "").strip().lower()
        point_count = data.get("generation_point_count")
        legacy_generation_status = data.get("generation_status")
        if isinstance(legacy_generation_status, dict):
            legacy_status = str(legacy_generation_status.get("status") or "").strip().lower()
            legacy_point_count = legacy_generation_status.get("point_count")
            if legacy_status in {"failed", "empty"}:
                return False
            if isinstance(legacy_point_count, int) and legacy_point_count <= 0:
                return False
        elif status in {"failed", "empty"}:
            return False
        if isinstance(point_count, int) and point_count <= 0:
            return False

        if all(dim in result for dim in dimension_keys):
            if not _dimension_map_ok(result):
                return False
            return any(
                sub_values
                for dim in dimension_keys
                for sub_values in result.get(dim, {}).values()
                if isinstance(sub_values, list)
            )
        if not result:
            return False
        if not all(isinstance(value, dict) and _dimension_map_ok(value) for value in result.values()):
            return False
        return any(
            sub_values
            for model_values in result.values()
            if isinstance(model_values, dict)
            for dim in dimension_keys
            for sub_values in model_values.get(dim, {}).values()
            if isinstance(sub_values, list)
        )

    @staticmethod
    def _default_capital_retention_hooks() -> List[Dict[str, Any]]:
        """
        返回默认的留资钩子列表。

        汽车行业当前不启用留资钩子功能，返回空列表。

        Returns:
            List[Dict[str, Any]]: 始终返回空列表。
        """
        return []

    @staticmethod
    def _extract_car_series_specs(payload: Dict[str, Any]) -> Optional[Any]:
        """
        提取车系下车型详细配置字段。

        兼容字段名：
        - car_series_specs
        - car_series_specs_db
        """
        if not isinstance(payload, dict):
            return None
        if "car_series_specs" in payload:
            return payload.get("car_series_specs")
        if "car_series_specs_db" in payload:
            return payload.get("car_series_specs_db")
        nested = payload.get("payload")
        if isinstance(nested, dict):
            if "car_series_specs" in nested:
                return nested.get("car_series_specs")
            if "car_series_specs_db" in nested:
                return nested.get("car_series_specs_db")
        return None

    @staticmethod
    def _extract_all_car_series(payload: Dict[str, Any]) -> Optional[Any]:
        """
        提取门店全量车型目录字段（构建 vehicle_catalog 的数据源）。

        兼容字段名：
        - all_car_series
        - all_car_series_db

        返回 None 表示本次请求未提供该字段（保持旧行为，不生成目录）；
        返回空列表表示明确无门店目录，同样不生成强制分类。
        """
        if not isinstance(payload, dict):
            return None
        if "all_car_series" in payload:
            return payload.get("all_car_series")
        if "all_car_series_db" in payload:
            return payload.get("all_car_series_db")
        nested = payload.get("payload")
        if isinstance(nested, dict):
            if "all_car_series" in nested:
                return nested.get("all_car_series")
            if "all_car_series_db" in nested:
                return nested.get("all_car_series_db")
        return None

    @classmethod
    def _build_vehicle_catalog_payload(
        cls,
        all_car_series: Any,
        car_series_specs: Any,
    ) -> Optional[Dict[str, Any]]:
        """
        从门店全量目录与直播车型配置构建两段式 vehicle_catalog 载荷。

        结构：names_text（轻量名称清单，注入 controls 小模型判断）+
        series_details（按车系名索引的详情检索库）+ spec_to_series
        （车型名→车系映射）。answer 侧按控制结果返回的名称检索，
        只把命中车系的 fact_text 注入主提示词。

        all_car_series 缺失（None）或为空列表时返回 None：
        不生成空的强制分类，回答侧继续使用原有 live_subjects/竞品逻辑。
        """
        return build_vehicle_catalog_payload(all_car_series, car_series_specs)

    @classmethod
    def _build_car_specs_description(cls, car_series_specs: Any) -> str:
        """
        将 car_series_specs 中的车型明细转为主 Prompt 易消费的自然语言描述。
        """
        if not isinstance(car_series_specs, list):
            return ""

        # 当前车系是否有自定义价：有则跳过官方指导价字段渲染（§5.3 自定义价优先）。
        series_has_custom_price = False

        # 将任意值转为字符串，None 返回空字符串
        def _text(value: Any) -> str:
            return "" if value is None else str(value).strip()

        # 将任意值转为数值，无法转换或布尔值返回 None
        def _number(value: Any) -> Optional[float]:
            if isinstance(value, bool):
                return None
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):
                stripped = value.strip()
                if not stripped:
                    return None
                try:
                    return float(stripped)
                except ValueError:
                    return None
            return None

        # 格式化数值，整数不显示小数点，小数保留最多两位
        def _format_number(value: float) -> str:
            if value.is_integer():
                return str(int(value))
            return f"{value:.2f}".rstrip("0").rstrip(".")

        # 格式化价格为易读形式，>=10000 转为"万元"
        def _format_price(value: Any) -> str:
            number = _number(value)
            if number is None or number <= 0:
                return ""
            if number >= 10000:
                return f"{_format_number(number / 10000)}万元"
            return f"{_format_number(number)}元"

        # 转为"万"口径文本（不带"元"），供"综合优惠后 xx 万起"话术拼接。
        def _format_wan(value: Any) -> str:
            number = _number(value)
            if number is None or number <= 0:
                return ""
            return _format_number(number / 10000)


        # 格式化价格区间，相同价格只显示一个
        def _format_price_range(low_value: Any, high_value: Any) -> str:
            low = _format_price(low_value)
            high = _format_price(high_value)
            if low and high:
                return low if low == high else f"{low}-{high}"
            return low or high

        # 格式化带单位的数值
        def _format_unit(value: Any, unit: str, *, allow_zero: bool = False) -> str:
            number = _number(value)
            if number is None:
                return ""
            if number < 0 or (number == 0 and not allow_zero):
                return ""
            return f"{_format_number(number)}{unit}"

        # 格式化日期为"YYYY年MM月DD日"或"YYYY年MM月"形式
        def _format_date(value: Any) -> str:
            text = _text(value)
            if not text:
                return ""
            dotted_parts = text.split(".")
            if len(dotted_parts) == 2 and all(part.isdigit() for part in dotted_parts):
                return f"{int(dotted_parts[0])}年{int(dotted_parts[1])}月"
            parts = text.replace("/", "-").split("-")
            if len(parts) != 3 or not all(part.isdigit() for part in parts):
                return text
            try:
                year = int(parts[0])
                month = int(parts[1])
                day = int(parts[2])
            except ValueError:
                return text
            if year <= 0 or not (1 <= month <= 12) or not (1 <= day <= 31):
                return text
            return f"{year}年{month}月{day}日"

        # 格式化销售状态码为中文描述（1=在售，2=停售，3=预售）
        def _format_sale_status(value: Any) -> str:
            status_code = _number(value)
            if status_code is None or not status_code.is_integer():
                return ""
            return {
                1: "在售",
                2: "停售",
                3: "预售",
            }.get(int(status_code), "")

        # 若值非空，向 parts 列表追加"标签+值"格式的文本
        def _append_clause(parts: List[str], label: str, value: Any) -> None:
            text = _text(value)
            if text:
                parts.append(f"{label}{text}")

        policy_fields = (
            "preferential_policy",
            "subsidy_policy",
            "replacement_policy",
            "finance_policy",
            "warranty_policy",
            "selling_points",
            "additional_policy",
            "delivery_time",
        )

        def _is_generic_policy(value: Any) -> bool:
            normalized = "".join(
                char
                for char in _text(value)
                if char not in " ，。；：、,.!?！？"
            )
            return len(normalized) <= 16 and normalized.startswith(
                ("都是有", "均有", "都有", "有优惠", "有补贴", "有置换", "有金融", "有质保")
            )

        def _effective_policy_value(
            series: Dict[str, Any],
            spec: Optional[Dict[str, Any]],
            field: str,
        ) -> str:
            series_value = _text(series.get(field))
            spec_value = _text(spec.get(field)) if isinstance(spec, dict) else ""
            if not spec_value:
                return series_value
            if _is_generic_policy(spec_value) and series_value and not _is_generic_policy(series_value):
                return series_value
            return spec_value

        def _build_policy_lines(series_items: List[Dict[str, Any]]) -> List[str]:
            output: List[str] = []

            def _sentence_value(value: Any) -> str:
                return _text(value).rstrip("。.!！")

            for field in policy_fields:
                label = cls._CAR_SPECS_ROOT_FIELD_LABELS[field]
                scopes: List[Dict[str, Any]] = []
                for series in series_items:
                    series_name = _text(series.get("series_name")) or "未命名车系"
                    specs = [
                        spec
                        for spec in series.get("car_specs") or []
                        if isinstance(spec, dict)
                    ]
                    if not specs:
                        value = _effective_policy_value(series, None, field)
                        if value:
                            scopes.append(
                                {
                                    "series_name": series_name,
                                    "model_names": [],
                                    "all_models": True,
                                    "value": value,
                                }
                            )
                        continue

                    values_to_models: Dict[str, List[str]] = {}
                    for index, spec in enumerate(specs):
                        value = _effective_policy_value(series, spec, field)
                        if not value:
                            continue
                        model_name = _text(spec.get("spec_name")) or f"车型{index + 1}"
                        values_to_models.setdefault(value, []).append(model_name)
                    for value, model_names in values_to_models.items():
                        scopes.append(
                            {
                                "series_name": series_name,
                                "model_names": model_names,
                                "all_models": len(model_names) == len(specs),
                                "value": value,
                            }
                        )

                if not scopes:
                    continue

                all_series_names = [
                    _text(series.get("series_name")) or "未命名车系"
                    for series in series_items
                    if isinstance(series, dict)
                ]
                series_wide_scopes = [scope for scope in scopes if scope["all_models"]]
                if (
                    len(all_series_names) > 1
                    and
                    len(series_wide_scopes) == len(all_series_names)
                    and len({scope["series_name"] for scope in series_wide_scopes})
                    == len(all_series_names)
                    and len({scope["value"] for scope in series_wide_scopes}) == 1
                    and len(scopes) == len(series_wide_scopes)
                ):
                    output.append(
                        f"全部车系{label}：{_sentence_value(series_wide_scopes[0]['value'])}。"
                    )
                    continue

                series_by_value: Dict[str, List[str]] = {}
                model_scopes: List[Dict[str, Any]] = []
                for scope in scopes:
                    if scope["all_models"]:
                        series_by_value.setdefault(scope["value"], []).append(
                            scope["series_name"]
                        )
                    else:
                        model_scopes.append(scope)
                for value, series_names in series_by_value.items():
                    output.append(
                        f"车系【{'、'.join(series_names)}】{label}：{_sentence_value(value)}。"
                    )
                for scope in model_scopes:
                    output.append(
                        f"车系【{scope['series_name']}】车型【{'、'.join(scope['model_names'])}】"
                        f"{label}：{_sentence_value(scope['value'])}。"
                    )
            return output

        # 标准化配置分组名称，处理别名（如 base_info -> basic）
        def _normalize_section_name(name: Any) -> str:
            text = _text(name)
            if not text:
                return ""
            return cls._CAR_SPECS_SECTION_ALIASES.get(text, text)

        # 获取字段的中文标签名称
        def _field_label(section: str, key: str) -> str:
            section_labels = cls._CAR_SPECS_CONTEXT_FIELD_LABELS.get(section, {})
            if key in section_labels:
                return section_labels[key]
            return section_labels.get(_normalize_section_name(key), "") or key

        # 判断配置分组是否启用（非禁用分组）
        def _is_section_enabled(section_name: str) -> bool:
            return section_name not in cls._CAR_SPECS_DISABLED_SECTIONS

        # 判断字段是否在白名单中（无白名单限制则全部允许）
        def _is_field_allowed(section_key: str, field_key: str) -> bool:
            base_section = section_key.split(".", 1)[0]
            allowed_fields = cls._CAR_SPECS_SECTION_FIELD_WHITELIST.get(base_section)
            if allowed_fields is None:
                return True
            return field_key in allowed_fields

        # 拼接标签和值，避免重复前缀
        def _combine_label_value(label: str, value_text: str) -> str:
            if not label:
                return value_text
            if value_text.startswith(label):
                return value_text
            return f"{label}{value_text}"

        # 根据字段类型格式化字段值（价格、日期、布尔、数值等）
        def _format_field_value(field_key: str, value: Any) -> str:
            if value is None:
                return ""
            if isinstance(value, str):
                text = value.strip()
                if not text:
                    return ""
                if field_key in cls._CAR_SPECS_PRICE_FIELDS:
                    formatted_price = _format_price(text)
                    if formatted_price:
                        return formatted_price
                if field_key in cls._CAR_SPECS_DATE_FIELDS:
                    return _format_date(text)
                return text
            if isinstance(value, bool):
                return "是" if value else "否"
            if isinstance(value, (int, float)):
                if field_key in cls._CAR_SPECS_PRICE_FIELDS:
                    return _format_price(value)
                if field_key in {"market_time", "release_time"}:
                    return _format_date(value)
                return _format_number(float(value))
            return _text(value)

        # 将列表类型的值用"、"拼接为扁平字符串
        def _flatten_simple_items(items: Any) -> str:
            if isinstance(items, list):
                values = [_flatten_simple_items(item) for item in items]
                return "、".join(value for value in values if value)
            return _text(items)

        # 渲染一个配置分组下的所有字段，并保留字段标识，便于多车型时做差异压缩。
        def _render_section_entries(section_key: str, section_data: Dict[str, Any]) -> List[Dict[str, str]]:
            section_entries: List[Dict[str, str]] = []
            for key, raw_value in section_data.items():
                if key in cls._CAR_SPECS_IGNORED_KEYS:
                    continue
                if not _is_field_allowed(section_key, key):
                    continue
                # §5.3 自定义价优先：有自定义价时跳过官方指导价字段，避免主模型被两套价格干扰
                if series_has_custom_price and key in cls._OFFICIAL_GUIDE_PRICE_FIELDS:
                    continue
                label = _field_label(section_key, key)
                entry_id = f"{section_key}.{key}"
                if isinstance(raw_value, dict):
                    nested_entries = _render_section_entries(f"{section_key}.{key}", raw_value)
                    if nested_entries:
                        nested_text = "；".join(entry["text"] for entry in nested_entries)
                        if label:
                            text = f"{label}：{nested_text}"
                        else:
                            text = nested_text
                        section_entries.append(
                            {
                                "id": entry_id,
                                "section_key": section_key,
                                "label": label,
                                "text": text,
                            }
                        )
                    continue
                if isinstance(raw_value, list):
                    rendered_values = []
                    for item in raw_value:
                        if isinstance(item, dict):
                            nested_text = "；".join(
                                entry["text"] for entry in _render_section_entries(f"{section_key}.{key}", item)
                            )
                            if nested_text:
                                rendered_values.append(nested_text)
                        else:
                            item_text = _format_field_value(key, item)
                            if item_text:
                                rendered_values.append(item_text)
                    if rendered_values:
                        section_entries.append(
                            {
                                "id": entry_id,
                                "section_key": section_key,
                                "label": label,
                                "text": _combine_label_value(label, "、".join(rendered_values)),
                            }
                        )
                    continue
                value_text = _format_field_value(key, raw_value)
                if value_text:
                    section_entries.append(
                        {
                            "id": entry_id,
                            "section_key": section_key,
                            "label": label,
                            "text": _combine_label_value(label, value_text),
                        }
                    )
            return section_entries

        # 提取旧版车型概要信息（年款、厂商、级别、价格等）为文本片段列表
        def _extract_old_style_spec_parts(spec: Dict[str, Any], spec_detail: Dict[str, Any]) -> List[str]:
            spec_parts: List[str] = []
            _append_clause(spec_parts, "年款", spec.get("year") or spec_detail.get("year"))
            spec_sale_status = _format_sale_status(spec.get("sale_status") or spec_detail.get("sale_status"))
            if spec_sale_status:
                spec_parts.append(f"销售状态{spec_sale_status}")
            _append_clause(spec_parts, "厂商", spec_detail.get("factory"))
            _append_clause(spec_parts, "级别", spec_detail.get("level") or spec_detail.get("sub_level"))
            _append_clause(spec_parts, "能源类型", spec_detail.get("energy_type"))
            release_time = _format_date(spec_detail.get("release_time"))
            if release_time:
                spec_parts.append(f"上市时间{release_time}")
            driving_range = _format_unit(spec_detail.get("range"), "公里", allow_zero=True)
            if driving_range:
                spec_parts.append(f"续航{driving_range}")
            capacity = _format_unit(spec_detail.get("capacity_l"), "L", allow_zero=True)
            if capacity:
                spec_parts.append(f"排量{capacity}")
            _append_clause(spec_parts, "变速箱", spec_detail.get("gearbox_type"))
            # §5.3 自定义价优先：有自定义价时不再渲染官方指导价（车型级概要），只报自定义价
            if not series_has_custom_price:
                price = _format_price(spec.get("factory_guide_price") or spec_detail.get("factory_guide_price"))
                if price:
                    spec_parts.append(f"厂商指导价{price}")
            custom_price = _format_price_range(
                spec.get("custom_lowest_price"),
                spec.get("custom_highest_price"),
            )
            if custom_price:
                spec_parts.append(f"自定义价格{custom_price}")
            _append_clause(spec_parts, "颜色", spec_detail.get("color"))
            return spec_parts

        # 判断车型详情中是否包含新版详细配置分组数据
        def _has_new_spec_sections(spec_detail: Dict[str, Any]) -> bool:
            for key, value in spec_detail.items():
                if key in cls._CAR_SPECS_SECTION_LABELS and isinstance(value, dict):
                    return True
            return False

        def _build_spec_detail_sections(spec_detail: Dict[str, Any]) -> List[Dict[str, Any]]:
            if not _has_new_spec_sections(spec_detail):
                return []

            section_names = []
            for section_name in cls._CAR_SPECS_SECTION_ORDER:
                if _is_section_enabled(section_name) and isinstance(spec_detail.get(section_name), dict):
                    section_names.append(section_name)
            for section_name, section_value in spec_detail.items():
                normalized_section_name = _normalize_section_name(section_name)
                if (
                    _is_section_enabled(normalized_section_name)
                    and normalized_section_name != "spec"
                    and normalized_section_name in cls._CAR_SPECS_SECTION_LABELS
                    and isinstance(section_value, dict)
                    and normalized_section_name not in section_names
                ):
                    section_names.append(normalized_section_name)

            sections: List[Dict[str, Any]] = []
            for section_name in section_names:
                section_value = spec_detail.get(section_name)
                if not isinstance(section_value, dict):
                    alias_candidates = [
                        raw_name
                        for raw_name, mapped_name in cls._CAR_SPECS_SECTION_ALIASES.items()
                        if mapped_name == section_name
                    ]
                    for alias_name in alias_candidates:
                        candidate = spec_detail.get(alias_name)
                        if isinstance(candidate, dict):
                            section_value = candidate
                            break
                if not isinstance(section_value, dict):
                    continue
                entries = _render_section_entries(section_name, section_value)
                if entries:
                    sections.append(
                        {
                            "section_name": section_name,
                            "label": cls._CAR_SPECS_SECTION_LABELS.get(section_name, section_name),
                            "entries": entries,
                        }
                    )
            return sections

        def _render_sections(sections: List[Dict[str, Any]]) -> str:
            rendered_sections = []
            for section in sections:
                entries = section.get("entries")
                if not isinstance(entries, list) or not entries:
                    continue
                rendered_sections.append(
                    f"{section.get('label') or section.get('section_name')}："
                    f"{'；'.join(entry.get('text', '') for entry in entries if entry.get('text'))}"
                )
            return "。".join(text for text in rendered_sections if text)

        def _entry_lookup(sections: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
            lookup: Dict[str, Dict[str, str]] = {}
            for section in sections:
                entries = section.get("entries")
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    entry_id = entry.get("id")
                    if isinstance(entry_id, str) and entry_id:
                        lookup[entry_id] = entry
            return lookup

        def _add_diff_entry(
            sections: List[Dict[str, Any]],
            section_name: str,
            section_label: str,
            entry_text: str,
        ) -> None:
            if not entry_text:
                return
            for section in sections:
                if section.get("section_name") == section_name:
                    section["entries"].append({"text": entry_text})
                    return
            sections.append(
                {
                    "section_name": section_name,
                    "label": section_label,
                    "entries": [{"text": entry_text}],
                }
            )

        def _build_diff_sections(
            *,
            base_sections: List[Dict[str, Any]],
            current_sections: List[Dict[str, Any]],
            common_entry_ids: set,
        ) -> List[Dict[str, Any]]:
            base_lookup = _entry_lookup(base_sections)
            current_lookup = _entry_lookup(current_sections)
            diff_sections: List[Dict[str, Any]] = []

            for section in current_sections:
                section_name = str(section.get("section_name") or "")
                section_label = str(section.get("label") or section_name)
                entries = section.get("entries")
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    entry_id = entry.get("id")
                    entry_text = entry.get("text")
                    if not isinstance(entry_id, str) or entry_id in common_entry_ids:
                        continue
                    if not isinstance(entry_text, str) or not entry_text:
                        continue
                    base_entry = base_lookup.get(entry_id)
                    if base_entry is None:
                        _add_diff_entry(diff_sections, section_name, section_label, f"{entry_text}（基准无此项）")
                    elif base_entry.get("text") != entry_text:
                        _add_diff_entry(
                            diff_sections,
                            section_name,
                            section_label,
                            f"{entry_text}（基准：{base_entry.get('text', '')}）",
                        )

            for section in base_sections:
                section_name = str(section.get("section_name") or "")
                section_label = str(section.get("label") or section_name)
                entries = section.get("entries")
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    entry_id = entry.get("id")
                    entry_text = entry.get("text")
                    if (
                        isinstance(entry_id, str)
                        and entry_id not in common_entry_ids
                        and entry_id not in current_lookup
                        and isinstance(entry_text, str)
                        and entry_text
                    ):
                        _add_diff_entry(diff_sections, section_name, section_label, f"缺少{entry_text}（基准有）")
            return diff_sections

        def _common_entry_ids(detail_sections_by_spec: List[List[Dict[str, Any]]]) -> set:
            if not detail_sections_by_spec:
                return set()
            lookups = [_entry_lookup(sections) for sections in detail_sections_by_spec]
            if not lookups:
                return set()
            common_ids = set(lookups[0].keys())
            for lookup in lookups[1:]:
                common_ids &= set(lookup.keys())
            return {
                entry_id
                for entry_id in common_ids
                if all(lookup.get(entry_id, {}).get("text") == lookups[0][entry_id].get("text") for lookup in lookups)
            }

        def _append_detail_lines(
            lines: List[str],
            series_title: str,
            spec_records: List[Dict[str, Any]],
        ) -> None:
            detail_records = [
                record
                for record in spec_records
                if isinstance(record.get("sections"), list) and record.get("sections")
            ]
            if not detail_records:
                return
            if len(detail_records) == 1:
                record = detail_records[0]
                detail_text = _render_sections(record["sections"])
                if detail_text:
                    lines.append(f"{series_title}{record['title']}详细配置：{detail_text}。")
                return

            base_record = detail_records[0]
            base_title = str(base_record.get("title") or "基准车型")
            base_detail_text = _render_sections(base_record["sections"])
            if base_detail_text:
                lines.append(
                    f"{series_title}基准{base_title}详细配置"
                    f"（未在其他车型差异配置中出现的字段，为本车系通用参数）：{base_detail_text}。"
                )

            common_ids = _common_entry_ids([record["sections"] for record in detail_records])
            for record in detail_records[1:]:
                current_title = str(record.get("title") or "车型")
                diff_sections = _build_diff_sections(
                    base_sections=base_record["sections"],
                    current_sections=record["sections"],
                    common_entry_ids=common_ids,
                )
                diff_text = _render_sections(diff_sections)
                if diff_text:
                    lines.append(f"{series_title}{current_title}相对基准{base_title}差异配置：{diff_text}。")
                else:
                    lines.append(f"{series_title}{current_title}详细配置与基准{base_title}一致。")

        def _is_empty_value(value: Any) -> bool:
            if value is None:
                return True
            if isinstance(value, str):
                return not value.strip()
            if isinstance(value, (list, dict, tuple, set)):
                return not value
            return False

        def _series_group_key(series: Dict[str, Any], index: int) -> tuple:
            series_id = _text(series.get("car_series_id") or series.get("series_id"))
            if series_id:
                return ("id", series_id)
            series_name = _text(series.get("series_name"))
            if series_name:
                return ("name", series_name)
            return ("index", index)

        def _spec_group_key(spec: Dict[str, Any], series_index: int, spec_index: int) -> tuple:
            spec_id = _text(spec.get("car_spec_id") or spec.get("spec_id"))
            if spec_id:
                return ("id", spec_id)
            spec_name = _text(spec.get("spec_name"))
            if spec_name:
                return ("name", spec_name)
            return ("position", series_index, spec_index)

        def _merge_missing_values(target: Dict[str, Any], source: Dict[str, Any]) -> None:
            for key, value in source.items():
                current_value = target.get(key)
                if key in policy_fields and not _is_empty_value(value):
                    target[key] = copy.deepcopy(value)
                elif _is_empty_value(current_value) and not _is_empty_value(value):
                    target[key] = copy.deepcopy(value)
                elif isinstance(current_value, dict) and isinstance(value, dict):
                    _merge_missing_values(current_value, value)

        def _merge_car_series_specs(series_items: List[Any]) -> List[Dict[str, Any]]:
            merged_items: List[Dict[str, Any]] = []
            merged_by_key: Dict[tuple, Dict[str, Any]] = {}
            specs_by_series_key: Dict[tuple, Dict[tuple, Dict[str, Any]]] = {}

            for series_index, series in enumerate(series_items):
                if not isinstance(series, dict):
                    continue
                series_key = _series_group_key(series, series_index)
                merged = merged_by_key.get(series_key)
                if merged is None:
                    merged = {key: copy.deepcopy(value) for key, value in series.items() if key != "car_specs"}
                    merged["car_specs"] = []
                    merged_by_key[series_key] = merged
                    specs_by_series_key[series_key] = {}
                    merged_items.append(merged)
                else:
                    _merge_missing_values(
                        merged,
                        {key: value for key, value in series.items() if key != "car_specs"},
                    )

                car_specs = series.get("car_specs")
                if not isinstance(car_specs, list):
                    continue
                specs_by_key = specs_by_series_key[series_key]
                for spec_index, spec in enumerate(car_specs):
                    if not isinstance(spec, dict):
                        continue
                    spec_key = _spec_group_key(spec, series_index, spec_index)
                    existing_spec = specs_by_key.get(spec_key)
                    if existing_spec is not None:
                        _merge_missing_values(existing_spec, spec)
                        continue
                    copied_spec = copy.deepcopy(spec)
                    specs_by_key[spec_key] = copied_spec
                    merged["car_specs"].append(copied_spec)

            return merged_items

        merged_car_series_specs = _merge_car_series_specs(car_series_specs)
        lines: List[str] = _build_policy_lines(merged_car_series_specs)
        # 同一车系可能被拆成多条入参；先按车系归并，再在车系内部做基准/差异比较。
        for series in merged_car_series_specs:
            if not isinstance(series, dict):
                continue

            # 每个车系独立判定自定义价：有则跳过官方指导价字段渲染
            series_has_custom_price = bool(
                _number(series.get("custom_lowest_price"))
                or _number(series.get("custom_highest_price"))
            )

            series_name = _text(series.get("series_name"))
            series_title = f"车系【{series_name}】" if series_name else "车系"
            series_parts: List[str] = []
            price_range = _format_price_range(
                series.get("factory_guide_lowest_price"),
                series.get("factory_guide_highest_price"),
            )
            custom_price_range = _format_price_range(
                series.get("custom_lowest_price"),
                series.get("custom_highest_price"),
            )
            # §5.3 价格话术硬规则：自定义价优先于官方指导价，且不并列输出，
            # 否则主模型回答"裸车/落地价"时会误选官方指导价（实测瑞虎8自定义价7.99-10.99万被报成指导价9.99-15.39万）。
            if custom_price_range:
                custom_low = _format_wan(series.get("custom_lowest_price"))
                custom_high = _format_wan(series.get("custom_highest_price"))
                range_text = custom_low if custom_low == custom_high else f"{custom_low}-{custom_high}"
                series_parts.append(f"综合优惠后{range_text}万起")
            elif price_range:
                series_parts.append(f"厂商指导价{price_range}")
            series_sale_status = _format_sale_status(series.get("sale_status"))
            if series_sale_status:
                series_parts.append(f"销售状态{series_sale_status}")
            if series_parts:
                lines.append(f"{series_title}：{'；'.join(series_parts)}。")
            elif series_name:
                lines.append(f"{series_title}。")

            car_specs = series.get("car_specs")
            if not isinstance(car_specs, list):
                continue

            spec_records: List[Dict[str, Any]] = []
            for spec in car_specs:
                if not isinstance(spec, dict):
                    continue
                spec_detail = spec.get("spec_detail")
                if not isinstance(spec_detail, dict):
                    spec_detail = {}

                spec_name = _text(spec.get("spec_name"))
                spec_title = f"车型【{spec_name}】" if spec_name else "车型"
                spec_parts = _extract_old_style_spec_parts(spec, spec_detail)
                detail_sections = _build_spec_detail_sections(spec_detail)
                spec_records.append(
                    {
                        "title": spec_title,
                        "has_name": bool(spec_name),
                        "summary_parts": spec_parts,
                        "sections": detail_sections,
                    }
                )

            detail_record_count = sum(
                1
                for record in spec_records
                if isinstance(record.get("sections"), list) and record["sections"]
            )
            has_grouped_detailed_specs = detail_record_count > 1
            for record in spec_records:
                detail_sections = record.get("sections")
                if has_grouped_detailed_specs and isinstance(detail_sections, list) and detail_sections:
                    continue
                summary_parts = record.get("summary_parts")
                spec_title = str(record.get("title") or "车型")
                if isinstance(summary_parts, list) and summary_parts:
                    lines.append(f"{series_title}{spec_title}：{'；'.join(summary_parts)}。")
                elif record.get("has_name"):
                    lines.append(f"{series_title}{spec_title}。")

            _append_detail_lines(lines, series_title, spec_records)

        return "\n".join(lines).strip()

    def _use_legacy_dialogue_compression(self) -> bool:
        return False

    def _preserve_existing_original_params_on_finalize(self) -> bool:
        return False

    def _trace_for_unchanged_construct(
        self,
        existing_trace: Dict[str, Any],
        next_trace: Dict[str, Any],
    ) -> Dict[str, Any]:
        preserved = dict(next_trace)
        for key in ("script_knowledge", "knowledge_audit"):
            if key in existing_trace:
                preserved[key] = copy.deepcopy(existing_trace[key])
        return preserved

    def _build_construct_cache_shell(self, next_raw: Dict[str, Any]) -> Dict[str, Any]:
        locations: List[Dict[str, Any]] = []
        for raw_location in next_raw.get("locations") or []:
            if not isinstance(raw_location, dict):
                continue
            location: Dict[str, Any] = {
                "name": str(raw_location.get("name") or "").strip(),
                "trigger_words": copy.deepcopy(raw_location.get("trigger_words") or ""),
                "dialogues": [],
            }
            if "dialogue_meta" in raw_location:
                location["dialogue_meta"] = copy.deepcopy(raw_location.get("dialogue_meta") or [])
            locations.append(location)
        return {
            "id": str(next_raw.get("id") or "").strip(),
            "live_subjects": str(next_raw.get("live_subjects") or "").strip(),
            "start_dialogue": "",
            "fallback_answers": [],
            "locations": locations,
            "dialogues_flattened": [],
            "qa": copy.deepcopy(next_raw.get("qa") or []),
        }

    def _is_construct_cache_extension_current(
        self,
        *,
        payload: Dict[str, Any],
        existing_compressed: Optional[Dict[str, Any]],
        existing_trace: Optional[Dict[str, Any]],
    ) -> bool:
        if not isinstance(existing_compressed, dict):
            return False
        data_id = self._extract_data_id(payload)
        if not data_id:
            return False
        answer_knowledge = self._read_json_any(
            self._cache_root / data_id / "answer_knowledge.json"
        )
        if not isinstance(answer_knowledge, dict):
            return False
        if answer_knowledge.get("knowledge_schema_version") != KNOWLEDGE_SCHEMA_VERSION:
            return False
        if answer_knowledge.get("runtime_projection_version") != RUNTIME_PROJECTION_VERSION:
            return False
        if answer_knowledge.get("model") != SCRIPT_KNOWLEDGE_MODEL:
            return False
        if answer_knowledge.get("prompt_version") != SCRIPT_KNOWLEDGE_PROMPT_VERSION:
            return False
        trace_knowledge = existing_trace.get("script_knowledge") if isinstance(existing_trace, dict) else None
        if not isinstance(trace_knowledge, dict):
            return False

        car_series_specs = self._extract_car_series_specs(payload)
        if car_series_specs is not None:
            expected_description = self._build_car_specs_description(car_series_specs)
            if existing_compressed.get(self._CAR_SPECS_DESCRIPTION_KEY) != expected_description:
                return False

        # 门店车型目录一致性：本次请求提供了 all_car_series 时，
        # 现有 compressed 中的 vehicle_catalog 必须与期望载荷完全一致，否则触发重建。
        all_car_series = self._extract_all_car_series(payload)
        if all_car_series is not None:
            expected_payload = self._build_vehicle_catalog_payload(
                all_car_series,
                car_series_specs,
            )
            if existing_compressed.get(VEHICLE_CATALOG_KEY) != expected_payload:
                return False
        return True

    def _apply_knowledge_routes_to_compressed(
        self,
        compressed: Dict[str, Any],
        answer_knowledge: Dict[str, Any],
    ) -> Dict[str, Any]:
        routes = answer_knowledge.get("routes")
        if not isinstance(routes, dict):
            return compressed
        next_compressed = dict(compressed)
        next_compressed["start_dialogue"] = ""
        next_compressed["fallback_answers"] = []
        next_compressed["dialogues_flattened"] = []

        locations: List[Dict[str, Any]] = []
        for source_location in routes.get("locations") or []:
            if not isinstance(source_location, dict):
                continue
            location: Dict[str, Any] = {
                "name": str(source_location.get("name") or "").strip(),
                "trigger_words": copy.deepcopy(source_location.get("trigger_words") or ""),
                "dialogues": [],
            }
            locations.append(location)
        next_compressed["locations"] = locations
        return next_compressed

    async def _finalize_compressed_for_construct(
        self,
        *,
        payload: Dict[str, Any],
        next_raw: Dict[str, Any],
        compressed: Dict[str, Any],
        existing_compressed: Optional[Dict[str, Any]],
        existing_trace: Optional[Dict[str, Any]],
        next_trace: Dict[str, Any],
        sell_point_data: Optional[Dict[str, Any]],
        force_full_rebuild: bool,
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        next_compressed = dict(compressed)
        car_series_specs = self._extract_car_series_specs(payload)
        if car_series_specs is not None:
            next_compressed[self._CAR_SPECS_DESCRIPTION_KEY] = self._build_car_specs_description(
                car_series_specs
            )
        elif isinstance(existing_compressed, dict) and self._CAR_SPECS_DESCRIPTION_KEY in existing_compressed:
            next_compressed[self._CAR_SPECS_DESCRIPTION_KEY] = existing_compressed.get(
                self._CAR_SPECS_DESCRIPTION_KEY
            )

        # 门店车型目录：all_car_series 存在且非空时全量重建两段式载荷；
        # 未提供时保留 existing 中的旧目录（若有）；空列表不生成强制分类。
        all_car_series = self._extract_all_car_series(payload)
        vehicle_catalog = self._build_vehicle_catalog_payload(
            all_car_series,
            car_series_specs,
        )
        if vehicle_catalog is not None:
            next_compressed[VEHICLE_CATALOG_KEY] = vehicle_catalog
        elif isinstance(existing_compressed, dict) and VEHICLE_CATALOG_KEY in existing_compressed:
            next_compressed[VEHICLE_CATALOG_KEY] = existing_compressed.get(VEHICLE_CATALOG_KEY)

        data_id = self._extract_data_id(payload)
        answer_knowledge_path = (
            self._cache_root / data_id / "answer_knowledge.json"
            if data_id
            else None
        )
        existing_answer_knowledge = (
            self._read_json_any(answer_knowledge_path)
            if answer_knowledge_path is not None
            else None
        )

        extractor = AutomotiveScriptKnowledgeExtractor(self._client)
        extractor.semantic_merge_enabled = True
        next_compressed, answer_knowledge, next_trace = await extractor.build(
            payload=payload,
            next_raw=next_raw,
            compressed=next_compressed,
            existing_compressed=existing_compressed,
            existing_answer_knowledge=existing_answer_knowledge,
            existing_trace=existing_trace,
            next_trace=next_trace,
            sell_point_data=sell_point_data,
            force_full_rebuild=force_full_rebuild,
        )
        if answer_knowledge_path is None:
            raise RuntimeError("汽车缓存缺少 scope_id，无法写入 answer_knowledge.json")
        self._write_json_atomic(answer_knowledge_path, answer_knowledge)
        return (
            self._apply_knowledge_routes_to_compressed(
                next_compressed,
                answer_knowledge,
            ),
            next_trace,
        )

    def _sync_automotive_extensions_to_compressed(
        self,
        *,
        base_dir: Path,
        data_id: str,
        car_series_specs: Any,
        all_car_series: Any,
    ) -> None:
        """
        将车型配置描述与门店车型目录同步写入 compressed.json 缓存文件。

        读取缓存目录下的 compressed.json：
        - 通过 _build_car_specs_description 将车型配置库原始数据转为主 Prompt
          可消费的自然语言描述，写入 car_specs_description 字段；
        - 通过 _build_vehicle_catalog_payload 从门店全量目录构建两段式
          vehicle_catalog（names_text 轻量清单 + series_details 检索库 +
          spec_to_series 映射），写入 vehicle_catalog 字段。

        两者在同一次读改写中原子合并写入；若内容与缓存中已有内容一致则
        跳过写入，避免不必要的 I/O 操作。

        Args:
            base_dir: 缓存目录路径。
            data_id: 数据标识，用于日志追踪。
            car_series_specs: 车系车型配置原始数据（列表格式）。
            all_car_series: 门店全量车系目录原始数据（列表格式）。
        """
        compressed_path = base_dir / "compressed.json"
        compressed = self._read_json_any(compressed_path)
        if not isinstance(compressed, dict):
            self._log_construct_cache(data_id, "compressed.json 不存在或无效，跳过车型描述写入。")
            return

        next_compressed = dict(compressed)
        if car_series_specs is not None:
            next_compressed[self._CAR_SPECS_DESCRIPTION_KEY] = self._build_car_specs_description(
                car_series_specs
            )
        vehicle_catalog = self._build_vehicle_catalog_payload(
            all_car_series,
            car_series_specs,
        )
        if vehicle_catalog is not None:
            next_compressed[VEHICLE_CATALOG_KEY] = vehicle_catalog
        if next_compressed == compressed:
            self._log_construct_cache(data_id, "compressed.json 车型描述/车型目录无变更，跳过写入。")
            return

        self._write_json_atomic(compressed_path, next_compressed)
        catalog_note = ""
        if vehicle_catalog is not None:
            names_text = vehicle_catalog.get("names_text") or ""
            catalog_note = (
                f"，车型目录 series={len(vehicle_catalog.get('series_details') or {})}"
                f"/names_text_chars={len(names_text)}"
            )
        self._log_construct_cache(
            data_id,
            f"compressed.json 已写入车型描述，chars={len(next_compressed.get(self._CAR_SPECS_DESCRIPTION_KEY) or '')}{catalog_note}。",
        )

    @staticmethod
    def _read_json_any(path: Path) -> Optional[Any]:
        """
        安全读取 JSON 文件并返回解析后的数据。

        若文件不存在或 JSON 格式无效，返回 None，不抛出异常。
        用于缓存文件的容错读取。

        Args:
            path: JSON 文件路径。

        Returns:
            Optional[Any]: 解析后的 JSON 数据，失败时返回 None。
        """
        try:
            return load_cache_json(path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None

    @staticmethod
    def _extract_data_id(payload: Dict[str, Any]) -> str:
        """
        从载荷中提取数据标识 ID。

        优先从 payload 嵌套字段中获取 scope_id，其次获取 id 字段。
        用于缓存目录命名和日志追踪。

        Args:
            payload: 包含数据标识的字典载荷。

        Returns:
            str: 提取到的数据标识字符串，未找到时返回空字符串。
        """
        if not isinstance(payload, dict):
            return ""
        payload_root = payload.get("payload") if isinstance(payload.get("payload"), dict) else payload
        return str(payload_root.get("scope_id") or payload_root.get("id") or "").strip()

    def _validate_staged_cache_scope(self, staged_root: Path, data_id: str) -> None:
        ok, details = verify_cache_integrity(
            staged_root,
            data_id,
            require_answer_knowledge=True,
        )
        if not ok:
            raise RuntimeError(f"汽车缓存暂存结果校验失败: {details}")

        staged_scope = staged_root / data_id
        compressed = self._read_json_any(staged_scope / "compressed.json")
        answer_knowledge = self._read_json_any(staged_scope / "answer_knowledge.json")
        trace = self._read_json_any(staged_scope / "trace.json")
        if not isinstance(compressed, dict) or not isinstance(answer_knowledge, dict) or not isinstance(trace, dict):
            raise RuntimeError(
                "汽车缓存暂存结果缺少有效 compressed.json、answer_knowledge.json 或 trace.json"
            )
        if answer_knowledge.get("knowledge_schema_version") != KNOWLEDGE_SCHEMA_VERSION:
            raise RuntimeError("汽车缓存暂存结果 answer_knowledge Schema 版本无效")
        if any(
            key in compressed
            for key in (
                "knowledge_schema_version",
                "script_knowledge",
                "effective_answer_knowledge",
            )
        ):
            raise RuntimeError("汽车缓存暂存结果仍在 compressed.json 中重复保存知识对象")
        if not isinstance(trace.get("script_knowledge"), dict):
            raise RuntimeError("汽车缓存暂存结果缺少脚本知识 trace")
        if not (staged_scope / "lead_capture_channel.json").is_file():
            raise RuntimeError("汽车缓存暂存结果缺少 lead_capture_channel.json")
        # 门店车型目录：存在时必须是两段式结构（names_text 非空文本 +
        # series_details/spec_to_series 为对象）；不存在时保持兼容。
        staged_catalog = compressed.get(VEHICLE_CATALOG_KEY)
        if staged_catalog is not None:
            if not isinstance(staged_catalog, dict):
                raise RuntimeError("汽车缓存暂存结果 vehicle_catalog 必须是对象")
            staged_names = staged_catalog.get("names_text")
            if not isinstance(staged_names, str) or not staged_names.strip():
                raise RuntimeError("汽车缓存暂存结果 vehicle_catalog.names_text 必须是非空文本")
            for sub_key in ("series_details", "spec_to_series"):
                if not isinstance(staged_catalog.get(sub_key), dict):
                    raise RuntimeError(
                        f"汽车缓存暂存结果 vehicle_catalog.{sub_key} 必须是对象"
                    )

    def _commit_staged_cache_scope(
        self,
        *,
        staged_scope: Path,
        target_scope: Path,
        backup_scope: Path,
    ) -> None:
        target_existed = target_scope.exists()
        try:
            if target_existed:
                target_scope.replace(backup_scope)
            staged_scope.replace(target_scope)
        except Exception:
            if backup_scope.exists() and not target_scope.exists():
                backup_scope.replace(target_scope)
            raise

        invalidate_cache_tree(target_scope)
        if backup_scope.exists():
            try:
                shutil.rmtree(backup_scope)
            except OSError as exc:
                self._log_construct_cache(
                    target_scope.name,
                    f"旧缓存备份清理失败，不影响新缓存发布: {exc}",
                )

    async def _construct_cache_in_place(
        self,
        payload: Dict[str, Any],
        *,
        force_full_rebuild: bool = False,
    ) -> None:
        """
        转换、验证、持久化并重新生成给定载荷的压缩缓存。

        逻辑与地产行业一致；`car_series_specs`/`all_car_series` 原始数据随入参
        保存在 `original_params.json`，并额外同步主 Prompt 可读取的车型描述与
        门店车型目录（vehicle_catalog）到 `compressed.json`。
        """
        data_id = self._extract_data_id(payload)
        if data_id:
            self._log_construct_cache(data_id, "汽车行业：使用脚本知识提取流程，绕过旧话术压缩。")

        car_series_specs = self._extract_car_series_specs(payload)
        all_car_series = self._extract_all_car_series(payload)

        await super().construct_cache(payload, force_full_rebuild=force_full_rebuild)

        if car_series_specs is None and all_car_series is None:
            return
        if not data_id:
            data_id = self._extract_data_id(payload)
        if not data_id:
            return

        base_dir = self._cache_root / data_id
        base_dir.mkdir(parents=True, exist_ok=True)

        self._sync_automotive_extensions_to_compressed(
            base_dir=base_dir,
            data_id=data_id,
            car_series_specs=car_series_specs,
            all_car_series=all_car_series,
        )

    async def construct_cache(self, payload: Dict[str, Any], *, force_full_rebuild: bool = False) -> None:
        data_id = self._extract_data_id(payload)
        if not data_id:
            await self._construct_cache_in_place(
                payload,
                force_full_rebuild=force_full_rebuild,
            )
            return

        target_scope = self._cache_root / data_id
        staging_root = self._cache_root / ".automotive-staging" / uuid.uuid4().hex
        staged_scope = staging_root / data_id
        backup_scope = staging_root / f"{data_id}.previous"
        staging_root.mkdir(parents=True, exist_ok=True)
        if target_scope.exists():
            shutil.copytree(target_scope, staged_scope)
        else:
            staged_scope.mkdir(parents=True, exist_ok=True)

        staged_agent = copy.copy(self)
        staged_agent._cache_root = staging_root
        try:
            await staged_agent._construct_cache_in_place(
                payload,
                force_full_rebuild=force_full_rebuild,
            )
            self._validate_staged_cache_scope(staging_root, data_id)
            self._commit_staged_cache_scope(
                staged_scope=staged_scope,
                target_scope=target_scope,
                backup_scope=backup_scope,
            )
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)

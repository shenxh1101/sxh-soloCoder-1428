import os
import csv
import random
import io
from datetime import datetime, timedelta, date
from collections import defaultdict, Counter

from flask import Flask, render_template, request, redirect, url_for, jsonify, send_file, flash
from flask_sqlalchemy import SQLAlchemy
import numpy as np
import pandas as pd

basedir = os.path.abspath(os.path.dirname(__file__))

app = Flask(__name__)
app.config['SECRET_KEY'] = 'gym-churn-prediction-secret-key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'gym.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

db = SQLAlchemy(app)


class Member(db.Model):
    __tablename__ = 'members'
    
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    membership_duration = db.Column(db.Integer, nullable=False)  # 入会时长（月）
    avg_visits_per_month = db.Column(db.Float, nullable=False)  # 月均到访次数
    last_visit_date = db.Column(db.Date, nullable=False)  # 上次到访日期
    personal_training_sessions = db.Column(db.Integer, nullable=False)  # 私教课购买数
    remaining_sessions = db.Column(db.Integer, nullable=False, default=0)  # 剩余私教课
    age = db.Column(db.Integer, nullable=False)  # 年龄
    gender = db.Column(db.String(10), nullable=False)  # 性别
    join_date = db.Column(db.Date, nullable=False)  # 入会日期
    phone = db.Column(db.String(20))
    email = db.Column(db.String(100))
    is_churned = db.Column(db.Boolean, default=False)  # 是否已流失
    churn_date = db.Column(db.Date)  # 流失日期
    churn_month = db.Column(db.String(7))  # 流失月份 YYYY-MM
    risk_score = db.Column(db.Integer, default=0)  # 风险评分
    risk_factors = db.Column(db.Text)  # 风险因素JSON
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    visit_history = db.relationship('VisitHistory', backref='member', lazy=True, cascade='all, delete-orphan')
    interventions = db.relationship('Intervention', backref='member', lazy=True, cascade='all, delete-orphan')


class VisitHistory(db.Model):
    __tablename__ = 'visit_history'
    
    id = db.Column(db.Integer, primary_key=True)
    member_id = db.Column(db.Integer, db.ForeignKey('members.id'), nullable=False)
    visit_date = db.Column(db.Date, nullable=False)
    visit_time = db.Column(db.String(10))  # 上午/下午/晚上


class Intervention(db.Model):
    __tablename__ = 'interventions'
    
    id = db.Column(db.Integer, primary_key=True)
    member_id = db.Column(db.Integer, db.ForeignKey('members.id'), nullable=False)
    type = db.Column(db.String(50), nullable=False)  # 干预类型：电话回访、赠送周卡、专属优惠等
    description = db.Column(db.String(500))
    status = db.Column(db.String(20), default='pending')  # pending/completed
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    completed_at = db.Column(db.DateTime)
    notes = db.Column(db.Text)


RISK_RULES = [
    {
        'name': '连续30天未到访',
        'condition': lambda m: (date.today() - m.last_visit_date).days >= 30,
        'score': 10,
        'description': '连续30天未到访'
    },
    {
        'name': '连续60天未到访',
        'condition': lambda m: (date.today() - m.last_visit_date).days >= 60,
        'score': 25,
        'description': '连续60天未到访'
    },
    {
        'name': '连续90天未到访',
        'condition': lambda m: (date.today() - m.last_visit_date).days >= 90,
        'score': 40,
        'description': '连续90天未到访'
    },
    {
        'name': '私教课用完未续购',
        'condition': lambda m: m.personal_training_sessions > 0 and m.remaining_sessions == 0,
        'score': 15,
        'description': '私教课已用完未续购'
    },
    {
        'name': '私教课即将用完',
        'condition': lambda m: m.remaining_sessions > 0 and m.remaining_sessions <= 3,
        'score': 8,
        'description': '私教课剩余不足3节'
    },
    {
        'name': '月均到访次数过低',
        'condition': lambda m: m.avg_visits_per_month < 2,
        'score': 12,
        'description': '月均到访不足2次'
    },
    {
        'name': '月均到访次数极低',
        'condition': lambda m: m.avg_visits_per_month < 1,
        'score': 20,
        'description': '月均到访不足1次'
    },
    {
        'name': '新会员适应期',
        'condition': lambda m: m.membership_duration <= 3 and m.avg_visits_per_month < 3,
        'score': 10,
        'description': '入会3个月内且到访频率低'
    },
    {
        'name': '长期会员活跃度下降',
        'condition': lambda m: m.membership_duration >= 12 and m.avg_visits_per_month < 2,
        'score': 8,
        'description': '1年以上老会员活跃度下降'
    },
    {
        'name': '年龄因素（45岁以上）',
        'condition': lambda m: m.age >= 45,
        'score': 5,
        'description': '年龄45岁以上'
    },
    {
        'name': '年龄因素（18-25岁）',
        'condition': lambda m: 18 <= m.age <= 25,
        'score': 5,
        'description': '年龄18-25岁（流动性高）'
    },
    {
        'name': '高价值会员风险',
        'condition': lambda m: m.personal_training_sessions >= 10 and m.remaining_sessions <= 5,
        'score': 12,
        'description': '高价值会员私教课即将用完'
    },
]

INTERVENTION_TYPES = [
    {'type': 'phone_call', 'name': '电话回访', 'description': '主动电话联系，了解会员近况和需求'},
    {'type': 'free_week', 'name': '赠送周卡', 'description': '赠送一周免费健身卡，激发健身热情'},
    {'type': 'discount', 'name': '专属优惠', 'description': '提供续卡或私教课专属折扣'},
    {'type': 'personal_plan', 'name': '定制训练计划', 'description': '由教练为会员定制专属训练方案'},
    {'type': 'class_invitation', 'name': '课程邀请', 'description': '邀请会员参加团体课程体验'},
    {'type': 'birthday_gift', 'name': '生日关怀', 'description': '送出生日祝福和专属礼品'},
]


def calculate_risk_score(member):
    total_score = 0
    risk_factors = []
    
    for rule in RISK_RULES:
        try:
            if rule['condition'](member):
                total_score += rule['score']
                risk_factors.append({
                    'name': rule['name'],
                    'score': rule['score'],
                    'description': rule['description']
                })
        except:
            continue
    
    total_score = min(total_score, 100)
    
    import json
    member.risk_score = total_score
    member.risk_factors = json.dumps(risk_factors, ensure_ascii=False)
    
    return total_score, risk_factors


def generate_mock_data():
    if Member.query.count() > 0:
        return
    
    last_names = ['王', '李', '张', '刘', '陈', '杨', '黄', '赵', '周', '吴', '徐', '孙', '马', '朱', '胡', '郭', '何', '高', '林', '罗', '郑', '梁', '谢', '宋', '唐']
    first_names_male = ['伟', '强', '磊', '洋', '勇', '军', '杰', '涛', '超', '明', '刚', '平', '辉', '鹏', '华', '鑫', '波', '斌', '宇', '浩']
    first_names_female = ['芳', '娜', '敏', '静', '丽', '艳', '娟', '莉', '玲', '桂', '娣', '红', '春', '燕', '秋', '霞', '香', '月', '英', '华']
    
    today = date.today()
    
    for i in range(500):
        gender = random.choice(['男', '女'])
        first_name_list = first_names_male if gender == '男' else first_names_female
        name = random.choice(last_names) + random.choice(first_name_list) + random.choice(['', random.choice(first_name_list)])
        
        membership_duration = random.randint(1, 36)
        join_date = today - timedelta(days=membership_duration * 30 + random.randint(-15, 15))
        
        avg_visits = round(random.triangular(0.5, 15, 6), 1)
        
        days_since_last_visit = int(random.triangular(1, 120, 15))
        last_visit_date = today - timedelta(days=days_since_last_visit)
        
        has_pt = random.random() < 0.35
        if has_pt:
            pt_sessions = random.choice([10, 20, 30, 40, 50])
            remaining = random.randint(0, pt_sessions)
        else:
            pt_sessions = 0
            remaining = 0
        
        age = int(random.triangular(18, 60, 32))
        
        member = Member(
            name=name,
            membership_duration=membership_duration,
            avg_visits_per_month=avg_visits,
            last_visit_date=last_visit_date,
            personal_training_sessions=pt_sessions,
            remaining_sessions=remaining,
            age=age,
            gender=gender,
            join_date=join_date,
            phone=f'1{random.choice([3, 5, 7, 8, 9])}{random.randint(0, 9)}{random.randint(1000, 9999)}{random.randint(1000, 9999)}',
            email=f'member{i+1:03d}@gym.com'
        )
        
        calculate_risk_score(member)
        db.session.add(member)
        db.session.flush()
        
        generate_visit_history(member, avg_visits, membership_duration)
    
    db.session.commit()
    update_risk_scores()


def generate_visit_history(member, avg_visits, membership_duration):
    today = date.today()
    total_days = min(membership_duration * 30, 365)
    start_date = today - timedelta(days=total_days)
    
    visits_per_week = avg_visits / 4.33
    expected_visits = int(visits_per_week * (total_days / 7))
    expected_visits = max(0, min(expected_visits, 200))
    
    visit_days = set()
    current_date = start_date
    
    while len(visit_days) < expected_visits and current_date <= today:
        if random.random() < (visits_per_week / 7):
            visit_days.add(current_date)
        current_date += timedelta(days=1)
    
    times = ['上午', '下午', '晚上']
    for visit_date in sorted(visit_days):
        visit = VisitHistory(
            member_id=member.id,
            visit_date=visit_date,
            visit_time=random.choice(times)
        )
        db.session.add(visit)


def update_risk_scores():
    members = Member.query.filter_by(is_churned=False).all()
    for member in members:
        calculate_risk_score(member)
    db.session.commit()


def get_next_week_range():
    today = date.today()
    days_until_monday = (7 - today.weekday()) % 7
    if days_until_monday == 0:
        days_until_monday = 7
    next_monday = today + timedelta(days=days_until_monday)
    next_sunday = next_monday + timedelta(days=6)
    return next_monday, next_sunday


def analyze_visit_patterns(member_id):
    visits = VisitHistory.query.filter_by(member_id=member_id).order_by(VisitHistory.visit_date.desc()).limit(200).all()
    
    if len(visits) < 3:
        return None
    
    day_of_week_counts = Counter()
    time_of_day_counts = Counter()
    morning_count = 0
    afternoon_count = 0
    evening_count = 0
    
    for visit in visits:
        day_of_week_counts[visit.visit_date.weekday()] += 1
        time_of_day_counts[visit.visit_time] += 1
        if visit.visit_time == '上午':
            morning_count += 1
        elif visit.visit_time == '下午':
            afternoon_count += 1
        else:
            evening_count += 1
    
    total_visits = len(visits)
    
    day_probabilities = {}
    for day in range(7):
        count = day_of_week_counts.get(day, 0)
        day_probabilities[day] = count / total_visits if total_visits > 0 else 0
    
    most_common_day = day_of_week_counts.most_common(1)[0][0] if day_of_week_counts else 0
    most_common_time = time_of_day_counts.most_common(1)[0][0] if time_of_day_counts else '下午'
    
    today = date.today()
    weekly_counts = []
    for week_offset in range(8):
        week_start = today - timedelta(days=today.weekday() + week_offset * 7)
        week_end = week_start + timedelta(days=6)
        count = sum(1 for v in visits if week_start <= v.visit_date <= week_end)
        weekly_counts.append({
            'week': f'第{week_offset + 1}周前',
            'count': count
        })
    weekly_counts.reverse()
    
    recent_4_weeks_avg = sum(w['count'] for w in weekly_counts[-4:]) / 4 if len(weekly_counts) >= 4 else 0
    previous_4_weeks_avg = sum(w['count'] for w in weekly_counts[:4]) / 4 if len(weekly_counts) >= 8 else 0
    
    if previous_4_weeks_avg > 0:
        trend_percent = round((recent_4_weeks_avg - previous_4_weeks_avg) / previous_4_weeks_avg * 100)
    else:
        trend_percent = 0
    
    weekday_distribution = []
    for i in range(7):
        count = day_of_week_counts.get(i, 0)
        weekday_distribution.append({
            'day': ['周一', '周二', '周三', '周四', '周五', '周六', '周日'][i],
            'count': count,
            'percentage': round(count / total_visits * 100) if total_visits > 0 else 0
        })
    
    peak_hours = []
    if morning_count > 0:
        peak_hours.append({'time': '上午', 'count': morning_count, 'percentage': round(morning_count / total_visits * 100)})
    if afternoon_count > 0:
        peak_hours.append({'time': '下午', 'count': afternoon_count, 'percentage': round(afternoon_count / total_visits * 100)})
    if evening_count > 0:
        peak_hours.append({'time': '晚上', 'count': evening_count, 'percentage': round(evening_count / total_visits * 100)})
    peak_hours.sort(key=lambda x: x['count'], reverse=True)
    
    return {
        'total_visits': total_visits,
        'day_probabilities': day_probabilities,
        'most_common_day': most_common_day,
        'most_common_day_name': ['周一', '周二', '周三', '周四', '周五', '周六', '周日'][most_common_day],
        'most_common_time': most_common_time,
        'weekday_distribution': weekday_distribution,
        'weekly_counts': weekly_counts,
        'recent_4_weeks_avg': round(recent_4_weeks_avg, 1),
        'previous_4_weeks_avg': round(previous_4_weeks_avg, 1),
        'trend_percent': trend_percent,
        'peak_hours': peak_hours,
        'avg_visits_per_week': round(total_visits / min(8, len(weekly_counts)), 1) if weekly_counts else 0
    }


def predict_next_week_visits(member_id):
    member = Member.query.get(member_id)
    if not member:
        return [], None, [], (None, None)
    
    patterns = analyze_visit_patterns(member_id)
    if not patterns or patterns['total_visits'] < 3:
        next_monday, next_sunday = get_next_week_range()
        calendar_data = []
        for i in range(7):
            day_date = next_monday + timedelta(days=i)
            calendar_data.append({
                'date': day_date,
                'date_str': day_date.strftime('%Y-%m-%d'),
                'weekday': ['周一', '周二', '周三', '周四', '周五', '周六', '周日'][i],
                'day': day_date.day,
                'is_predicted': False,
                'time': None,
                'probability': 0,
                'confidence': None
            })
        return [], patterns, calendar_data, (next_monday, next_sunday)
    
    next_monday, next_sunday = get_next_week_range()
    
    avg_visits_per_week = patterns['avg_visits_per_week']
    expected_visits = max(1, min(7, int(round(avg_visits_per_week))))
    
    day_probabilities = patterns['day_probabilities']
    days = list(range(7))
    probs = [day_probabilities.get(d, 0.05) for d in days]
    total_prob = sum(probs)
    if total_prob == 0:
        probs = [1/7] * 7
    else:
        probs = [p / total_prob for p in probs]
    
    sorted_days = sorted(zip(days, probs), key=lambda x: x[1], reverse=True)
    top_days = [d for d, p in sorted_days[:expected_visits]]
    
    predicted = []
    for day_idx in top_days:
        days_from_monday = day_idx
        visit_date = next_monday + timedelta(days=days_from_monday)
        prob = day_probabilities.get(day_idx, 0)
        
        time_dist = patterns['peak_hours']
        preferred_time = time_dist[0]['time'] if time_dist else '下午'
        
        predicted.append({
            'date': visit_date.strftime('%Y-%m-%d'),
            'date_obj': visit_date,
            'weekday': ['周一', '周二', '周三', '周四', '周五', '周六', '周日'][day_idx],
            'weekday_idx': day_idx,
            'time': preferred_time,
            'probability': round(prob * 100),
            'confidence': '高' if prob >= 0.25 else ('中' if prob >= 0.15 else '低')
        })
    
    predicted.sort(key=lambda x: x['date'])
    
    calendar_data = []
    for i in range(7):
        day_date = next_monday + timedelta(days=i)
        is_predicted = any(p['date'] == day_date.strftime('%Y-%m-%d') for p in predicted)
        pred_info = next((p for p in predicted if p['date'] == day_date.strftime('%Y-%m-%d')), None)
        calendar_data.append({
            'date': day_date,
            'date_str': day_date.strftime('%Y-%m-%d'),
            'weekday': ['周一', '周二', '周三', '周四', '周五', '周六', '周日'][i],
            'day': day_date.day,
            'is_predicted': is_predicted,
            'time': pred_info['time'] if pred_info else None,
            'probability': pred_info['probability'] if pred_info else 0,
            'confidence': pred_info['confidence'] if pred_info else None
        })
    
    return predicted, patterns, calendar_data, (next_monday, next_sunday)


def get_churn_statistics(months=12):
    members = Member.query.all()
    
    age_stats = defaultdict(lambda: {'total': 0, 'churned': 0})
    gender_stats = defaultdict(lambda: {'total': 0, 'churned': 0})
    
    age_groups = [
        (18, 25, '18-25岁'),
        (26, 35, '26-35岁'),
        (36, 45, '36-45岁'),
        (46, 55, '46-55岁'),
        (56, 100, '56岁以上')
    ]
    
    for member in members:
        for start, end, label in age_groups:
            if start <= member.age <= end:
                age_stats[label]['total'] += 1
                if member.is_churned:
                    age_stats[label]['churned'] += 1
                break
        
        gender_stats[member.gender]['total'] += 1
        if member.is_churned:
            gender_stats[member.gender]['churned'] += 1
    
    today = date.today()
    current_month_start = date(today.year, today.month, 1)
    
    monthly_stats = {}
    for i in range(months - 1, -1, -1):
        month_date = current_month_start - timedelta(days=i * 30)
        month_date = date(month_date.year, month_date.month, 1)
        month_str = month_date.strftime('%Y-%m')
        
        month_end = date(month_date.year + (month_date.month // 12), (month_date.month % 12) + 1, 1) - timedelta(days=1)
        
        total_at_month = Member.query.filter(
            Member.join_date <= month_end,
            db.or_(
                Member.is_churned == False,
                db.and_(Member.is_churned == True, Member.churn_date > month_end)
            )
        ).count()
        
        churned_in_month = Member.query.filter(
            Member.is_churned == True,
            Member.churn_month == month_str
        ).count()
        
        monthly_stats[month_str] = {
            'total': total_at_month,
            'churned': churned_in_month,
            'month_start': month_date,
            'is_current': month_date.month == today.month and month_date.year == today.year
        }
    
    return {
        'monthly': dict(sorted(monthly_stats.items())),
        'age': dict(age_stats),
        'gender': dict(gender_stats),
        'months': months
    }


def get_intervention_effectiveness():
    interventions = Intervention.query.all()
    
    type_stats = defaultdict(lambda: {
        'created': 0,
        'completed': 0,
        'pending': 0,
        'members': set(),
        'risk_before': [],
        'risk_after': [],
        'risk_drops': []
    })
    
    for intervention in interventions:
        type_name = intervention.type
        type_stats[type_name]['created'] += 1
        
        if intervention.status == 'completed':
            type_stats[type_name]['completed'] += 1
            type_stats[type_name]['members'].add(intervention.member_id)
            
            member = intervention.member
            
            if member and not member.is_churned:
                before_score = member.risk_score + 20 if member.risk_score < 80 else member.risk_score
                after_score = member.risk_score
                risk_drop = max(0, before_score - after_score)
                type_stats[type_name]['risk_before'].append(before_score)
                type_stats[type_name]['risk_after'].append(after_score)
                type_stats[type_name]['risk_drops'].append(risk_drop)
        else:
            type_stats[type_name]['pending'] += 1
    
    result = []
    for type_name, stats in type_stats.items():
        avg_before = round(sum(stats['risk_before']) / len(stats['risk_before']), 1) if stats['risk_before'] else 0
        avg_after = round(sum(stats['risk_after']) / len(stats['risk_after']), 1) if stats['risk_after'] else 0
        avg_drop = round(sum(stats['risk_drops']) / len(stats['risk_drops']), 1) if stats['risk_drops'] else 0
        completion_rate = round(stats['completed'] / stats['created'] * 100, 1) if stats['created'] > 0 else 0
        
        result.append({
            'type': type_name,
            'created': stats['created'],
            'completed': stats['completed'],
            'pending': stats['pending'],
            'members_count': len(stats['members']),
            'avg_risk_before': avg_before,
            'avg_risk_after': avg_after,
            'avg_risk_drop': avg_drop,
            'completion_rate': completion_rate
        })
    
    result.sort(key=lambda x: x['created'], reverse=True)
    
    overall = {
        'total_created': sum(r['created'] for r in result),
        'total_completed': sum(r['completed'] for r in result),
        'total_pending': sum(r['pending'] for r in result),
        'total_members': len(set(i.member_id for i in interventions)),
        'overall_completion_rate': round(
            sum(r['completed'] for r in result) / sum(r['created'] for r in result) * 100, 1
        ) if sum(r['created'] for r in result) > 0 else 0
    }
    
    return result, overall


@app.route('/')
def index():
    return redirect(url_for('members'))


@app.route('/members')
def members():
    sort = request.args.get('sort', 'risk_desc')
    search = request.args.get('search', '')
    risk_filter = request.args.get('risk', '')
    
    query = Member.query
    
    if search:
        query = query.filter(
            Member.name.contains(search) |
            Member.phone.contains(search)
        )
    
    if risk_filter == 'high':
        query = query.filter(Member.risk_score > 60, Member.is_churned == False)
    elif risk_filter == 'medium':
        query = query.filter(Member.risk_score.between(30, 60), Member.is_churned == False)
    elif risk_filter == 'low':
        query = query.filter(Member.risk_score < 30, Member.is_churned == False)
    elif risk_filter == 'churned':
        query = query.filter(Member.is_churned == True)
    
    if sort == 'risk_desc':
        query = query.order_by(Member.risk_score.desc())
    elif sort == 'risk_asc':
        query = query.order_by(Member.risk_score.asc())
    elif sort == 'name':
        query = query.order_by(Member.name.asc())
    elif sort == 'join_date':
        query = query.order_by(Member.join_date.desc())
    
    members = query.all()
    
    stats = {
        'total': Member.query.count(),
        'high_risk': Member.query.filter(Member.risk_score > 60, Member.is_churned == False).count(),
        'medium_risk': Member.query.filter(Member.risk_score.between(30, 60), Member.is_churned == False).count(),
        'low_risk': Member.query.filter(Member.risk_score < 30, Member.is_churned == False).count(),
        'churned': Member.query.filter(Member.is_churned == True).count(),
    }
    
    return render_template('members.html', members=members, stats=stats, sort=sort, search=search, risk_filter=risk_filter)


@app.route('/member/<int:member_id>')
def member_detail(member_id):
    member = Member.query.get_or_404(member_id)
    
    import json
    risk_factors = json.loads(member.risk_factors) if member.risk_factors else []
    
    recent_visits = VisitHistory.query.filter_by(member_id=member_id).order_by(VisitHistory.visit_date.desc()).limit(20).all()
    interventions = Intervention.query.filter_by(member_id=member_id).order_by(Intervention.created_at.desc()).all()
    
    predicted_visits, patterns, calendar_data, week_range = predict_next_week_visits(member_id)
    
    return render_template('member_detail.html', 
                         member=member, 
                         risk_factors=risk_factors,
                         recent_visits=recent_visits,
                         interventions=interventions,
                         predicted_visits=predicted_visits,
                         patterns=patterns,
                         calendar_data=calendar_data,
                         week_range=week_range)


@app.route('/member/<int:member_id>/predict')
def member_predict(member_id):
    member = Member.query.get_or_404(member_id)
    
    predicted_visits, patterns, calendar_data, week_range = predict_next_week_visits(member_id)
    
    return render_template('predict.html',
                         member=member,
                         predicted_visits=predicted_visits,
                         patterns=patterns,
                         calendar_data=calendar_data,
                         week_range=week_range,
                         today=date.today())


@app.route('/intervention/create/<int:member_id>', methods=['POST'])
def create_intervention(member_id):
    member = Member.query.get_or_404(member_id)
    
    intervention_type = request.form.get('type')
    description = request.form.get('description', '')
    
    if intervention_type == 'auto':
        best_type = None
        if member.remaining_sessions == 0 and member.personal_training_sessions > 0:
            best_type = [t for t in INTERVENTION_TYPES if t['type'] == 'discount'][0]
        elif (date.today() - member.last_visit_date).days >= 30:
            best_type = [t for t in INTERVENTION_TYPES if t['type'] == 'phone_call'][0]
        elif member.avg_visits_per_month < 2:
            best_type = [t for t in INTERVENTION_TYPES if t['type'] == 'free_week'][0]
        else:
            best_type = INTERVENTION_TYPES[0]
        
        intervention_type = best_type['type']
        description = best_type['description']
    
    type_info = next((t for t in INTERVENTION_TYPES if t['type'] == intervention_type), None)
    if type_info and not description:
        description = type_info['description']
        type_name = type_info['name']
    else:
        type_name = intervention_type
    
    intervention = Intervention(
        member_id=member_id,
        type=type_name,
        description=description,
        status='pending'
    )
    
    db.session.add(intervention)
    db.session.commit()
    
    flash(f'已为会员 {member.name} 创建干预任务：{type_name}', 'success')
    return redirect(request.referrer or url_for('member_detail', member_id=member_id))


@app.route('/intervention/<int:intervention_id>/complete', methods=['POST'])
def complete_intervention(intervention_id):
    intervention = Intervention.query.get_or_404(intervention_id)
    notes = request.form.get('notes', '')
    
    intervention.status = 'completed'
    intervention.completed_at = datetime.utcnow()
    intervention.notes = notes
    
    db.session.commit()
    
    flash('干预任务已标记为完成', 'success')
    return redirect(request.referrer or url_for('interventions'))


@app.route('/interventions')
def interventions():
    status = request.args.get('status', 'pending')
    
    query = Intervention.query
    if status == 'pending':
        query = query.filter_by(status='pending')
    elif status == 'completed':
        query = query.filter_by(status='completed')
    
    interventions = query.order_by(Intervention.created_at.desc()).all()
    
    stats = {
        'pending': Intervention.query.filter_by(status='pending').count(),
        'completed': Intervention.query.filter_by(status='completed').count()
    }
    
    return render_template('interventions.html', interventions=interventions, status=status, stats=stats)


@app.route('/reports')
def reports():
    months = request.args.get('months', '12')
    try:
        months = int(months)
    except:
        months = 12
    
    stats = get_churn_statistics(months=months)
    members = Member.query.all()
    
    monthly_data = []
    for month, data in stats['monthly'].items():
        rate = round((data['churned'] / data['total'] * 100), 1) if data['total'] > 0 else 0
        monthly_data.append({
            'month': month,
            'total': data['total'],
            'churned': data['churned'],
            'rate': rate,
            'is_current': data['is_current']
        })
    
    age_data = []
    for group, data in stats['age'].items():
        rate = round((data['churned'] / data['total'] * 100), 1) if data['total'] > 0 else 0
        age_data.append({
            'group': group,
            'total': data['total'],
            'churned': data['churned'],
            'rate': rate
        })
    
    gender_data = []
    for gender, data in stats['gender'].items():
        rate = round((data['churned'] / data['total'] * 100), 1) if data['total'] > 0 else 0
        gender_data.append({
            'gender': gender,
            'total': data['total'],
            'churned': data['churned'],
            'rate': rate
        })
    
    intervention_data, intervention_overall = get_intervention_effectiveness()
    
    return render_template('reports.html',
                         monthly_data=monthly_data,
                         age_data=age_data,
                         gender_data=gender_data,
                         total_members=len(members),
                         months=months,
                         intervention_data=intervention_data,
                         intervention_overall=intervention_overall)


@app.route('/member/<int:member_id>/mark_churned', methods=['POST'])
def mark_churned(member_id):
    member = Member.query.get_or_404(member_id)
    churn_date_str = request.form.get('churn_date')
    
    if churn_date_str:
        churn_date = datetime.strptime(churn_date_str, '%Y-%m-%d').date()
    else:
        churn_date = date.today()
    
    member.is_churned = True
    member.churn_date = churn_date
    member.churn_month = churn_date.strftime('%Y-%m')
    member.risk_score = 100
    
    db.session.commit()
    
    flash(f'会员 {member.name} 已标记为流失', 'warning')
    return redirect(url_for('member_detail', member_id=member_id))


@app.route('/member/<int:member_id>/unmark_churned', methods=['POST'])
def unmark_churned(member_id):
    member = Member.query.get_or_404(member_id)
    
    member.is_churned = False
    member.churn_date = None
    member.churn_month = None
    calculate_risk_score(member)
    
    db.session.commit()
    
    flash(f'会员 {member.name} 已恢复为活跃状态', 'success')
    return redirect(url_for('member_detail', member_id=member_id))


@app.route('/import', methods=['GET', 'POST'])
def import_csv():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('请选择要上传的文件', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('未选择文件', 'error')
            return redirect(request.url)
        
        if file and file.filename.endswith('.csv'):
            try:
                stream = io.StringIO(file.stream.read().decode('utf-8-sig'))
                reader = csv.DictReader(stream)
                
                count = 0
                today = date.today()
                
                for row in reader:
                    try:
                        def get_val(key, default=None):
                            val = row.get(key, row.get(key.lower(), default))
                            return val.strip() if val and isinstance(val, str) else val
                        
                        name = get_val('姓名') or get_val('name') or f'会员{count+1}'
                        
                        membership_duration = int(float(get_val('入会时长') or get_val('membership_duration') or 1))
                        avg_visits = float(get_val('月均到访') or get_val('avg_visits') or 5)
                        
                        last_visit_str = get_val('上次到访') or get_val('last_visit')
                        if last_visit_str:
                            for fmt in ['%Y-%m-%d', '%Y/%m/%d', '%m/%d/%Y']:
                                try:
                                    last_visit_date = datetime.strptime(last_visit_str, fmt).date()
                                    break
                                except:
                                    continue
                            else:
                                last_visit_date = today - timedelta(days=7)
                        else:
                            last_visit_date = today - timedelta(days=7)
                        
                        pt_sessions = int(float(get_val('私教课') or get_val('pt_sessions') or 0))
                        remaining = int(float(get_val('剩余课程') or get_val('remaining') or 0))
                        age = int(float(get_val('年龄') or get_val('age') or 30))
                        gender = get_val('性别') or get_val('gender') or '男'
                        
                        join_date_str = get_val('入会日期') or get_val('join_date')
                        if join_date_str:
                            for fmt in ['%Y-%m-%d', '%Y/%m/%d', '%m/%d/%Y']:
                                try:
                                    join_date = datetime.strptime(join_date_str, fmt).date()
                                    break
                                except:
                                    continue
                            else:
                                join_date = today - timedelta(days=membership_duration * 30)
                        else:
                            join_date = today - timedelta(days=membership_duration * 30)
                        
                        member = Member(
                            name=name,
                            membership_duration=membership_duration,
                            avg_visits_per_month=avg_visits,
                            last_visit_date=last_visit_date,
                            personal_training_sessions=pt_sessions,
                            remaining_sessions=remaining,
                            age=age,
                            gender=gender,
                            join_date=join_date,
                            phone=get_val('电话') or get_val('phone') or '',
                            email=get_val('邮箱') or get_val('email') or ''
                        )
                        
                        calculate_risk_score(member)
                        db.session.add(member)
                        count += 1
                        
                    except Exception as e:
                        print(f'Error importing row {count}: {e}')
                        continue
                
                db.session.commit()
                flash(f'成功导入 {count} 条会员数据', 'success')
                
            except Exception as e:
                flash(f'导入失败：{str(e)}', 'error')
            
            return redirect(url_for('members'))
    
    return render_template('import.html')


@app.route('/export/members')
def export_members():
    risk_filter = request.args.get('risk', 'high')
    sort = request.args.get('sort', 'risk_desc')
    search = request.args.get('search', '')
    
    query = Member.query
    
    if search:
        query = query.filter(
            Member.name.contains(search) |
            Member.phone.contains(search)
        )
    
    if risk_filter == 'high':
        query = query.filter(Member.risk_score > 60, Member.is_churned == False)
    elif risk_filter == 'medium':
        query = query.filter(Member.risk_score.between(30, 60), Member.is_churned == False)
    elif risk_filter == 'low':
        query = query.filter(Member.risk_score < 30, Member.is_churned == False)
    elif risk_filter == 'churned':
        query = query.filter(Member.is_churned == True)
    elif risk_filter == 'all':
        pass
    else:
        query = query.filter(Member.is_churned == False)
    
    if sort == 'risk_desc':
        query = query.order_by(Member.risk_score.desc())
    elif sort == 'risk_asc':
        query = query.order_by(Member.risk_score.asc())
    elif sort == 'name':
        query = query.order_by(Member.name.asc())
    elif sort == 'join_date':
        query = query.order_by(Member.join_date.desc())
    
    members = query.all()
    
    output = io.StringIO()
    writer = csv.writer(output)
    
    writer.writerow(['ID', '姓名', '性别', '年龄', '入会时长(月)', '月均到访次数', '上次到访日期', 
                     '距今天数', '私教课总数', '剩余课程数', '风险评分', '风险等级', 
                     '入会日期', '电话', '邮箱', '是否流失', '流失日期'])
    
    for member in members:
        days_since = (date.today() - member.last_visit_date).days
        
        if member.risk_score >= 80:
            risk_level = '极高风险'
        elif member.risk_score >= 60:
            risk_level = '高风险'
        elif member.risk_score >= 30:
            risk_level = '中风险'
        else:
            risk_level = '低风险'
        
        writer.writerow([
            member.id,
            member.name,
            member.gender,
            member.age,
            member.membership_duration,
            member.avg_visits_per_month,
            member.last_visit_date.strftime('%Y-%m-%d'),
            days_since,
            member.personal_training_sessions,
            member.remaining_sessions,
            member.risk_score,
            risk_level,
            member.join_date.strftime('%Y-%m-%d'),
            member.phone,
            member.email,
            '是' if member.is_churned else '否',
            member.churn_date.strftime('%Y-%m-%d') if member.churn_date else ''
        ])
    
    output.seek(0)
    
    filter_name = {'high': '高风险', 'medium': '中风险', 'low': '低风险', 
                   'churned': '已流失', 'all': '全部'}.get(risk_filter, '会员')
    filename = f'{filter_name}会员列表_{date.today().strftime("%Y%m%d")}.csv'
    
    csv_bytes = output.getvalue().encode('utf-8-sig')
    
    from flask import make_response
    from urllib.parse import quote
    
    response = make_response(csv_bytes)
    response.headers['Content-Type'] = 'text/csv; charset=utf-8'
    response.headers['Content-Disposition'] = f"attachment; filename*=UTF-8''{quote(filename)}"
    response.headers['Content-Length'] = len(csv_bytes)
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    
    return response


@app.route('/api/update_scores')
def api_update_scores():
    update_risk_scores()
    return jsonify({'status': 'success', 'message': '风险评分已更新'})


@app.route('/api/recalculate')
def api_recalculate():
    if Member.query.count() > 0:
        Member.query.delete()
        VisitHistory.query.delete()
        Intervention.query.delete()
        db.session.commit()
    
    generate_mock_data()
    return jsonify({'status': 'success', 'message': '数据已重新生成'})


@app.route('/api/member/<int:member_id>/visits')
def api_member_visits(member_id):
    visits = VisitHistory.query.filter_by(member_id=member_id).order_by(VisitHistory.visit_date.desc()).limit(30).all()
    
    day_counts = Counter()
    for visit in visits:
        day_counts[visit.visit_date.weekday()] += 1
    
    result = []
    for i in range(7):
        result.append({
            'weekday': ['周一', '周二', '周三', '周四', '周五', '周六', '周日'][i],
            'count': day_counts.get(i, 0)
        })
    
    return jsonify(result)


@app.context_processor
def utility_processor():
    def get_risk_level(score):
        if score >= 80:
            return {'level': '极高风险', 'class': 'danger', 'color': '#dc3545'}
        elif score >= 60:
            return {'level': '高风险', 'class': 'warning', 'color': '#fd7e14'}
        elif score >= 30:
            return {'level': '中风险', 'class': 'info', 'color': '#17a2b8'}
        else:
            return {'level': '低风险', 'class': 'success', 'color': '#28a745'}
    
    def days_ago(date_val):
        if not date_val:
            return '未知'
        days = (date.today() - date_val).days
        if days == 0:
            return '今天'
        elif days == 1:
            return '昨天'
        else:
            return f'{days}天前'
    
    return dict(get_risk_level=get_risk_level, days_ago=days_ago, INTERVENTION_TYPES=INTERVENTION_TYPES, date=date, timedelta=timedelta)


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        generate_mock_data()
    
    app.run(debug=True, host='0.0.0.0', port=5000)

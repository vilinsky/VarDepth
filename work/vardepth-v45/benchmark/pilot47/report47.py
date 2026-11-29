"""Generate the measured comparison report from the checked aggregate evidence."""
from collections import defaultdict
import argparse
import json
from pathlib import Path


MODES=('lowpass','wgs2','wgs8','wgs','wes','hybrid')
NAMES={'lowpass':'Low-cov WGS','wgs2':'WGS, 10% чтений','wgs8':'WGS, 35% чтений','wgs':'WGS',
       'wes':'WES','hybrid':'Low-cov WGS + WES'}
METRIC_NAMES={'snp':'SNP','indel':'Indel 1–50 п. н.'}
MODELS=('v46r','v47','deepvariant','quilt2')

CYCLES={
    1:'Логистическая модель, VarDepth и классический pileup',
    2:'Деревья, VarDepth и GLIMPSE2 с indel-правдоподобиями',
    3:'Деревья, VarDepth и GLIMPSE2 с плоскими indel-правдоподобиями',
    4:'Деревья, VarDepth и диплоидный консенсус pileup 2.0',
    5:'Два pileup и FreeBayes вместе с VarDepth',
    6:'Все источники, логистическая модель',
    7:'Все источники, деревья и признаки контекста',
    8:'Модель без контекста референса и плотности соседних кандидатов',
    9:'Модель без независимых признаков поддержки фрагментами',
    10:'Разложение только при точном восстановлении исходных диплоидных последовательностей',
    11:'Разложение и повторное обучение с обоими типами признаков',
    12:'Подтверждение новых indel в повторах и более строгая смена генотипа',
    13:'Разложение и добавление кандидатов с сохранением исходных генотипов',
    14:'Разложение и удаление слабых вызовов',
    15:'Зафиксированный выбор варианта отдельно по режимам',
}


def read(path):
    return json.loads(path.read_bytes())


def as_percent(value, decimals=2):
    if value is None:return '—'
    return f'{100*value:.{decimals}f}'.replace('.',',')


def number(value):
    return f'{value:,}'.replace(',',' ')


def get_type(scores,band,variant):
    metric=scores['metrics'][band]
    result=metric['classes']['SNP'] if variant=='snp' else metric['short_indels_1_50']
    return result


def f1(scores,band,variant):
    q=get_type(scores,band,variant)
    return None if q is None or q['truth_tp']+q['fn']==0 else q['f1']


def table(lines,heading,rows):
    lines+=['','| '+' | '.join(heading)+' |','|'+'|'.join(['---']*len(heading))+'|']
    lines+=['| '+' | '.join(map(str,row))+' |' for row in rows]
    lines+=['']


def compare(root,stage,method,mode):
    return read(root/stage/'scores'/f'{mode}-{method}.json')


def make(root):
    metadata=read(root/'INPUTS.json')['regions']
    freezes=read(root/'FREEZE.json')
    chosen=read(root/'SELECTION.json')
    depth=read(root/'confirm/DEPTHS.json')
    scores={(m,t):compare(root,'confirm',t,m) for m in MODES for t in (*MODELS,'split-only')}
    items=[]; outcomes={}
    for mode in MODES:
        for variant in ('snp','indel'):
            for band in ('all','outside') if mode=='hybrid' else ('all','capture') if mode=='wes' else ('all',):
                values={method:f1(scores[mode,method],band,variant) for method in MODELS}
                active={m:values[m] for m in ('deepvariant','quilt2') if values[m] is not None}
                highest=max(active.values(),default=None)
                q=get_type(scores[mode,'v47'],band,variant)
                total=q['truth_tp']+q['fn']
                result={'mode':mode,'band':band,'variant':variant,'truth':total,'f1':values,
                        'passes_available_comparators':highest is not None and values['v47'] is not None and values['v47']+1e-12>=highest,
                        'delta_vs_best_comparator':values['v47']-highest if highest is not None and values['v47'] is not None else None}
                outcomes[mode,band,variant]=result
                items.append(result)
    evaluated=[p for p in items if p['band']=='all' and p['delta_vs_best_comparator'] is not None]
    successes=sum(p['passes_available_comparators'] for p in evaluated)
    (root/'TARGET_CHECK.json').write_text(json.dumps({'goal_reached':successes==len(evaluated) and len(evaluated)==12,
                 'primary_success':successes,'primary_total':len(evaluated),'scores':items},indent=2)+'\n')
    first=metadata['confirm'];lo,hi=first['holdout_bed0']
    lines=['# VarDepth v47. Поиск причин ошибок и 15 циклов улучшений','',
           f'На подтверждающем участке HG002 v47 достиг или превысил лучший доступный результат в {successes} из {len(evaluated)} основных сравнений. '
           'Улучшения сосредоточены на промежуточных покрытиях и низкопокрытых indel. Для WGS при полном покрытии сохраняется разрыв с DeepVariant, а для SNP при низком покрытии — с QUILT2.',
           '',f'Проверены chr22 [{lo//10**6}, {hi//10**6}) Мб, {number(depth["masks"]["all"]["bases"])} уверенных оснований GIAB. '
           'Один зарегистрированный интервал HG005 использовали для подгонки и отбора. Отдельный участок HG002 использовали для проверки после фиксации. '
           'Оба образца ранее появлялись в разработке VarDepth. HG002 также упоминается в истории обучения DeepVariant. '
           '[План](PROTOCOL.json) · [Контрольная сумма модели до проверки](FREEZE.json) · '
           '[История обучения DeepVariant](https://github.com/google/deepvariant/releases/tag/v1.9.0).',
           '', '## Сравнение на HG002','',
           'У всех методов совпадали BAM соответствующего режима, референс и маска. Идентификаторы HG002, HG005 и их родителей исключены из общей панели NYGC. '
           'Для WES использован профиль DeepVariant WES, для остальных режимов профиль WGS. QUILT2 2.0.4 в этих запусках сохранил только SNP. '
           'Сопоставлялись полные диплоидные генотипы через RTG vcfeval 3.13. Длина коротких indel составляет 1–50 п. н. '
           'F1 оценивается в масштабе 0–100%. Прочерк соответствует неподдерживаемому классу или отсутствию эталонных вариантов. '
           '[Контроль запусков](COMPARATORS_VERIFIED.json) · [Проверка VarDepth](STUDY_VERIFIED.json) · '
           '[Проверка представления вариантов](https://pmc.ncbi.nlm.nih.gov/articles/PMC6699627/).']
    rows=[]
    for p in items:
        mode,band,typ=p['mode'],p['band'],p['variant']
        if band=='all' and mode in ('wes','hybrid'):
            detail='все уверенные области'
        elif band=='outside':detail='вне мишени и флангов ±100 п. н.'
        elif band=='capture':detail='только мишень'
        else:detail='все уверенные области'
        measured=depth['masks'][band]['assays'][mode]['mean_depth']
        f=p['f1']
        best='—' if p['delta_vs_best_comparator'] is None else '≥' if p['passes_available_comparators'] else '<'
        rows.append([NAMES[mode],detail,f'{measured:.2f}'.replace('.',','),METRIC_NAMES[typ],p['truth'],
                     *[as_percent(f[k]) for k in MODELS],best])
    table(lines,['Режим','Область','Глубина ×','Тип','Эталонных','v46r','v47','DeepVariant','QUILT2','К лучшему аналогу'],rows)
    lines+=['## Вклад разложения составных записей','',
            'У части составных вызовов ALT включает несколько событий. Перед разложением программа восстанавливает оба исходных гаплотипа из нормализованных компонентов и проверяет точное совпадение последовательностей. '
            'Неоднозначные, конфликтующие и пересекающиеся компоненты сохраняются в исходном виде. '
            'Влияние представления на сопоставление видно в отдельном запуске без переоценки генотипов. После разложения модель может выбирать дозировку отдельных аллелей и добавлять кандидаты со слабой исходной поддержкой.']
    rows=[]
    for mode in MODES:
        band='outside' if mode=='hybrid' else 'all'
        for typ in ('snp','indel'):
            start=get_type(scores[mode,'v46r'],band,typ);end=get_type(scores[mode,'v47'],band,typ)
            rows.append([NAMES[mode],METRIC_NAMES[typ],*[as_percent(f1(scores[mode,k],band,typ)) for k in ('v46r','split-only','v47')],
                        f"{start['fp']} → {end['fp']}",f"{start['fn']} → {end['fn']}"])
    table(lines,['Режим','Тип','v46r F1','Только разложение','v47 F1','FP','FN'],rows)
    lines+=['У гибридного режима в этой таблице учитываются уверенные области вне мишени и её флангов. Контроль с одним разложением применён после фиксации модели. Он показывает, какую часть изменения F1 даёт само представление вызовов.',
            '', '## Что показали окрестности ошибок','']
    audit=read(root/'audit/audit/lowpass-v46r.json')['strata']
    low=audit['fn']['indel']['counts']
    orig=read(root/'audit/audit/wgs-v46r.json')['strata']
    high=orig['fp']['indel']['counts']
    lines+=[
        f'В исходном диагностическом участке HG002 низкое покрытие дало {low["total"]} пропущенных коротких indel. '
        f'У {low["single_alt_fragment"]} нормализованный ALT поддерживал один фрагмент, у {low["multiple_alt_fragments"]} — несколько, у {low["unsupported_alt"]} — ни одного по CIGAR. '
        f'Ещё {low["complex_or_unresolved_representation"]} имели сложное представление. Для {low["not_in_native_catalog"]} точный простой ALT отсутствовал в исходном каталоге VarDepth. '
        'Это мотивировало пополнение каталога одиночными качественными фрагментами и отдельную проверку их влияния на ложноположительные вызовы. [Диагностика low-cov WGS](audit/audit/lowpass-v46r.json).',
        '',
        f'В WGS при полном покрытии того же участка {high["repeat_homopolymer_ge6"]} из {high["total"]} ложных коротких indel совпали с локальным гомополимером длины ≥6. '
        'Например, у chr22:20 377 724 нормализованный indel на одну базу поддерживали 20 фрагментов по CIGAR, и рядом был гомополимер длиной 11. '
        'Само число гапов не разрешило расхождение с эталоном в этой окрестности. '
        'В chr22:20 965 088 восемь фрагментов поддерживали гомозиготную вставку, зарегистрированную в эталоне. Исходный вызов пропустил её, а два варианта pileup и FreeBayes нашли тот же генотип. '
        '[Диагностика WGS](audit/audit/wgs-v46r.json) · [Повторы и ошибки выравнивания](https://pmc.ncbi.nlm.nih.gov/articles/PMC4271055/).',
        '',
        'Точные молекулярные счётчики объединяют мейты по библиотеке и имени фрагмента. При конфликтующих наблюдениях фрагмент учитывается как неоднозначный. '
        'Статистика по примерам зависит от нормализации отдельных аллелей. Сложные представления выделены отдельно, а F1 оценивался на сопоставленных гаплотипах.',
        '', '### Отдельная оценка в повторах и областях низкой картируемости',
        '', 'Для дополнительной оценки применялись маски GIAB v3.6. У гибрида также исключена мишень с флангами. Строки со слишком малым числом вариантов оставлены с их фактическим знаменателем. '
        '[Каталог GIAB](https://www.nature.com/articles/s41467-024-53260-y) · [Паспорта масок](confirm/CONTEXT_SOURCES.json).']
    rows=[]
    for mode in ('lowpass','wgs','hybrid'):
        for label,russian in [('AllTandemRepeats','повторы'),('lowmappabilityall','низкая картируемость')]:
            metrics=[read(root/'confirm/contexts'/f'{mode}-{label}-{method}.json') for method in ('v46r','v47','deepvariant')]
            for typ in ('snp','indel'):
                if metrics[0]['metrics']:
                    ref=get_type(metrics[0],'all',typ)
                    rows.append([NAMES[mode],russian,METRIC_NAMES[typ],ref['truth_tp']+ref['fn'],*[as_percent(f1(m,'all',typ)) for m in metrics]])
                else:rows.append([NAMES[mode],russian,METRIC_NAMES[typ],0,'—','—','—'])
    table(lines,['Режим','Страта','Тип','Эталонных вариантов','v46r','v47','DeepVariant'],rows)
    trio=[read(root/'confirm/contexts'/f'wgs-AllTandemRepeats-{method}.json') for method in ('v46r','v47','deepvariant')]
    before,after,other=[get_type(m,'all','indel') for m in trio]
    lines+=['В тандемных повторах WGS оценка indel у выбранного v47 снизилась с '+as_percent(before['f1'])+
            '% до '+as_percent(after['f1'])+'%. FP выросли с '+str(before['fp'])+' до '+str(after['fp'])+
            ', а FN снизились с '+str(before['fn'])+' до '+str(after['fn'])+
            '. У DeepVariant в той же маске F1 составил '+as_percent(other['f1'])+
            '%. Чистый рост FP в повторах равен общему росту FP по всему уверенному участку WGS.']
    lines+=['## Результаты всех циклов на HG005','',
            'Для подгонки использовались [23, 24) Мб chr22, для калибровки [24, 25) Мб. Сравнение полных вызовов выполнено на объединённом участке. '
            'На последнем шаге для каждого режима выбрали наилучшую сумму приростов F1 при сохранении остальных оцениваемых показателей. '
            'У WES в выборе учитывалась доступная оценка внутри мишени, у гибрида — оценка за мишенью. Выбор и веса записаны перед открытием оценок HG002.']
    rows=[]
    for n,text in CYCLES.items():
        method=f'r{n:02}' if n<15 else 'v47'
        row=[n,text]
        for mode in MODES:
            band='outside' if mode=='hybrid' else 'all'
            calc=compare(root,'development',method,mode)
            marker=' *' if n<15 and chosen[mode]['round']==str(n).zfill(2) else ''
            row.append(' / '.join(as_percent(f1(calc,band,typ)) for typ in ('snp','indel'))+marker)
        rows.append(row)
    table(lines,['Цикл','Подход',*[NAMES[k] for k in MODES]],rows)
    lines+=['В каждой ячейке приведены SNP / indel. Звёздочка отмечает выбранную политику режима. [Настройки и приросты](SELECTION.json).',
            '', '## Источники идей','',
            'QUILT2 восстанавливает гаплотипы по чтениям и большим панелям. GLIMPSE2 оптимизирует выбор референсных состояний для редких аллелей и низкой глубины, а его вызов с indel-правдоподобиями можно сравнить с панельным восстановлением при плоских правдоподобиях. '
            'В v47 их роль проверена через альтернативные признаки. QUILT2 и DeepVariant запускались отдельно, их вызовы в признаки и обучение не попадали. '
            '[QUILT2](https://www.nature.com/articles/s41467-025-67218-1) · [GLIMPSE2](https://www.nature.com/articles/s41588-023-01438-3) · '
            '[Настройки GLIMPSE2](https://odelaneau.github.io/GLIMPSE/docs/tutorials/getting_started/).',
            '', 'Молекулярная поддержка в FreeBayes и представление чтений в DeepVariant по-разному помогают различать реальные изменения и локальные артефакты. '
            'Мы измерили добавление независимых признаков fragment support, качество оснований и краёв чтения, согласованность нескольких источников и контекст повторов. '
            'В циклах проверены оба режима pileup, включая диплоидный консенсус для indel. '
            '[FreeBayes](https://arxiv.org/abs/1207.3907) · [DeepVariant](https://doi.org/10.1038/nbt.4235) · '
            '[BCFtools mpileup](https://samtools.github.io/bcftools/bcftools.html).',
            '', 'Результат относится к шести измеренным режимам на одном внешнем для текущего обучения региональном участке. '
            'Высокопокрытая WES-мишень содержала один эталонный короткий indel. Сравнение в ней чувствительно к единичным событиям. '
            'v47 упакован как экспериментальная надстройка, а исходный v46r доступен в прежней ветке.']
    (root/'REPORT_RU.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    make(p.parse_args().out)

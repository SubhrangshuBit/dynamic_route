####################### MedIMeta Benchmark #######################
dr_regular_template = [
    lambda c: f'a retinal fundus image showing {c}.',
    lambda c: f'a fundus photograph with {c}.',
    lambda c: f'a retinal image displaying {c}.',
    lambda c: f'a fundus photo showing {c}.',
    lambda c: f'a retinal photograph with {c}.',
]

fundus_template = [
    lambda c: f'a fundus image showing {c} findings.',
    lambda c: f'a retinal photograph with {c} appearance.',
    lambda c: f'a fundus photo displaying {c} condition.',
    lambda c: f'a retinal image showing {c} status.',
    lambda c: f'a fundus photograph with {c} characteristics.',
]

bus_template = [
    lambda c: f'a breast ultrasound image showing {c} lesion.',
    lambda c: f'a breast ultrasound scan with {c} findings.',
    lambda c: f'a breast ultrasound image displaying {c} tissue.',
    lambda c: f'a breast ultrasound scan showing {c} appearance.',
    lambda c: f'a breast ultrasound image with {c} characteristics.',
]

mammo_calc_template = [
    lambda c: f'a mammogram showing {c} calcifications.',
    lambda c: f'a mammographic image with {c} calcification pattern.',
    lambda c: f'a mammogram displaying {c} calcification distribution.',
    lambda c: f'a mammographic image showing {c} calcification type.',
    lambda c: f'a mammogram with {c} calcification appearance.',
]

mammo_mass_template = [
    lambda c: f'a mammogram showing {c} mass.',
    lambda c: f'a mammographic image with {c} mass appearance.',
    lambda c: f'a mammogram displaying {c} mass characteristics.',
    lambda c: f'a mammographic image showing {c} mass pattern.',
    lambda c: f'a mammogram with {c} mass findings.',
]

####################### 8 Vision Benchmark #######################

cars_template = [
    lambda c: f'a photo of a {c}.',
    lambda c: f'a photo of the {c}.',
    lambda c: f'a photo of my {c}.',
    lambda c: f'i love my {c}!',
    lambda c: f'a photo of my dirty {c}.',
    lambda c: f'a photo of my clean {c}.',
    lambda c: f'a photo of my new {c}.',
    lambda c: f'a photo of my old {c}.',
]

dtd_template = [
    lambda c: f'a photo of a {c} texture.',
    lambda c: f'a photo of a {c} pattern.',
    lambda c: f'a photo of a {c} thing.',
    lambda c: f'a photo of a {c} object.',
    lambda c: f'a photo of the {c} texture.',
    lambda c: f'a photo of the {c} pattern.',
    lambda c: f'a photo of the {c} thing.',
    lambda c: f'a photo of the {c} object.',
]

gtsrb_template = [
    lambda c: f'a zoomed in photo of a "{c}" traffic sign.',
    lambda c: f'a centered photo of a "{c}" traffic sign.',
    lambda c: f'a close up photo of a "{c}" traffic sign.',
]

mnist_template = [
    lambda c: f'a photo of the number: "{c}".',
]

eurosat_template = [
    lambda c: f'a centered satellite photo of {c}.',
    lambda c: f'a centered satellite photo of a {c}.',
    lambda c: f'a centered satellite photo of the {c}.',
]
resisc45_template = [
    lambda c: f'satellite imagery of {c}.',
    lambda c: f'aerial imagery of {c}.',
    lambda c: f'satellite photo of {c}.',
    lambda c: f'aerial photo of {c}.',
    lambda c: f'satellite view of {c}.',
    lambda c: f'aerial view of {c}.',
    lambda c: f'satellite imagery of a {c}.',
    lambda c: f'aerial imagery of a {c}.',
    lambda c: f'satellite photo of a {c}.',
    lambda c: f'aerial photo of a {c}.',
    lambda c: f'satellite view of a {c}.',
    lambda c: f'aerial view of a {c}.',
    lambda c: f'satellite imagery of the {c}.',
    lambda c: f'aerial imagery of the {c}.',
    lambda c: f'satellite photo of the {c}.',
    lambda c: f'aerial photo of the {c}.',
    lambda c: f'satellite view of the {c}.',
    lambda c: f'aerial view of the {c}.',
]

sun397_template = [
    lambda c: f'a photo of a {c}.',
    lambda c: f'a photo of the {c}.',
]

svhn_template = [
    lambda c: f'a photo of the number: "{c}".',
]


dataset_to_template = {
    'stanford_cars': cars_template,
    'dtd': dtd_template,
    'eurosat': eurosat_template,
    'gtsrb': gtsrb_template,
    'mnist': mnist_template,
    'resisc45': resisc45_template,
    'sun397': sun397_template,
    'svhn': svhn_template,
    # MedIMeta templates
    'dr_regular': dr_regular_template,
    'fundus': fundus_template,
    'bus': bus_template,
    'mammo_calc': mammo_calc_template,
    'mammo_mass': mammo_mass_template,
}


def get_templates(dataset_name):
    if dataset_name.endswith('Val'):
        return get_templates(dataset_name.replace('Val', ''))
    assert dataset_name in dataset_to_template, f'Unsupported dataset: {dataset_name}'
    return dataset_to_template[dataset_name]
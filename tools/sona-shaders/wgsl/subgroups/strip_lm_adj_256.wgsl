struct type_7_ {
    member: array<vec4<f32>>,
}

struct type_14_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: u32,
    member_5_: u32,
    member_6_: u32,
    member_7_: u32,
}

struct type_15_ {
    member: type_14_,
}

struct type_22_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
    member_6_: f32,
    member_7_: f32,
}

struct type_25_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
}

struct type_29_ {
    member: vec4<f32>,
    member_1_: vec4<f32>,
}

struct type_31_ {
    member: array<vec4<f32>, 4>,
    member_1_: vec4<f32>,
    member_2_: vec4<f32>,
    member_3_: f32,
}

struct type_32_ {
    member: vec4<f32>,
    member_1_: vec4<f32>,
    member_2_: vec4<f32>,
    member_3_: vec4<f32>,
    member_4_: vec4<f32>,
    member_5_: vec4<f32>,
    member_6_: vec4<f32>,
    member_7_: vec4<f32>,
}

var<private> wg_id_1_: vec3<u32>;
var<private> sg_lid_1_: u32;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_15_;
@group(0) @binding(1) 
var<storage> inputs: type_7_;
@group(0) @binding(4) 
var<storage> tile_checkpoints: type_7_;
@group(0) @binding(5) 
var<storage> upstream_adjs: type_7_;
@group(0) @binding(6) 
var<storage, read_write> downstream_adjs: type_7_;
@group(0) @binding(7) 
var<storage, read_write> param_grads: type_7_;
@group(0) @binding(8) 
var<storage, read_write> tile_adj_boundaries: type_7_;
@group(0) @binding(2) 
var<storage> mod_inputs: type_7_;
@group(0) @binding(3) 
var<storage> stage_params: type_7_;
var<workgroup> scan_scratch: array<f32, 1024>;

fn function_() {
    var local: array<type_25_, 4>;
    var local_1_: array<array<f32, 2>, 4>;
    var phi_1604_: vec4<f32>;
    var phi_1617_: vec4<f32>;
    var phi_1630_: vec4<f32>;
    var phi_1643_: vec4<f32>;
    var phi_1656_: vec4<f32>;
    var phi_1669_: vec4<f32>;
    var phi_1682_: vec4<f32>;
    var phi_1695_: vec4<f32>;
    var phi_1708_: vec4<f32>;
    var phi_1721_: vec4<f32>;
    var phi_1734_: vec4<f32>;
    var phi_1747_: vec4<f32>;
    var phi_1760_: vec4<f32>;
    var phi_1774_: vec4<f32>;
    var phi_1787_: vec4<f32>;
    var phi_1800_: vec4<f32>;
    var phi_1813_: vec4<f32>;
    var phi_1826_: vec4<f32>;
    var phi_1839_: vec4<f32>;
    var phi_1889_: u32;
    var phi_2416_: vec4<f32>;
    var phi_2428_: bool;
    var phi_2445_: bool;
    var phi_2462_: bool;
    var phi_2479_: bool;
    var phi_2501_: vec4<f32>;
    var phi_2513_: bool;
    var phi_2530_: bool;
    var phi_2547_: bool;
    var phi_2564_: bool;
    var phi_2571_: vec4<f32>;
    var phi_1914_: vec4<f32>;
    var phi_1930_: vec4<f32>;
    var phi_1931_: vec4<f32>;
    var phi_2095_: bool;
    var phi_2112_: bool;
    var phi_2129_: bool;
    var phi_2146_: bool;
    var phi_2163_: bool;
    var phi_2180_: bool;
    var phi_2276_: bool;
    var phi_2292_: bool;
    var phi_2308_: bool;
    var phi_2324_: bool;
    var phi_2345_: bool;
    var phi_2361_: bool;
    var phi_2377_: bool;
    var phi_2393_: bool;
    var phi_1946_: bool;
    var phi_1963_: bool;
    var phi_1980_: bool;
    var phi_2028_: bool;
    var phi_2044_: bool;
    var phi_2060_: bool;
    var phi_2076_: bool;
    var phi_2401_: type_29_;
    var phi_2572_: vec4<f32>;
    var phi_2573_: vec4<f32>;
    var phi_2574_: vec4<f32>;
    var phi_2575_: vec4<f32>;
    var phi_2576_: vec4<f32>;
    var phi_2577_: vec4<f32>;
    var phi_2578_: vec4<f32>;
    var phi_2579_: vec4<f32>;
    var phi_2626_: vec4<f32>;
    var phi_2639_: vec4<f32>;
    var phi_2652_: vec4<f32>;
    var phi_2665_: vec4<f32>;
    var phi_2601_: vec4<f32>;
    var phi_2614_: vec4<f32>;
    var phi_2666_: vec4<f32>;
    var phi_2667_: vec4<f32>;
    var phi_2668_: vec4<f32>;
    var phi_2669_: vec4<f32>;
    var phi_2670_: vec4<f32>;
    var phi_2671_: vec4<f32>;
    var phi_2672_: vec4<f32>;
    var phi_2673_: vec4<f32>;
    var phi_2675_: vec4<f32>;
    var phi_2676_: vec4<f32>;
    var phi_2677_: vec4<f32>;
    var phi_2678_: vec4<f32>;
    var phi_2679_: bool;
    var phi_2702_: vec4<f32>;
    var phi_2715_: vec4<f32>;
    var phi_2728_: vec4<f32>;
    var phi_2741_: vec4<f32>;
    var phi_19470_: bool;
    var phi_2743_: vec4<f32>;
    var phi_2746_: vec4<f32>;
    var phi_2748_: vec4<f32>;
    var phi_2750_: vec4<f32>;
    var phi_2752_: vec4<f32>;
    var phi_2754_: vec4<f32>;
    var phi_2756_: vec4<f32>;
    var phi_2758_: vec4<f32>;
    var phi_2760_: u32;
    var phi_2778_: f32;
    var phi_2895_: bool;
    var phi_2901_: f32;
    var phi_2902_: f32;
    var phi_2843_: f32;
    var phi_2844_: f32;
    var phi_2903_: f32;
    var phi_2914_: f32;
    var phi_3031_: bool;
    var phi_3037_: f32;
    var phi_3038_: f32;
    var phi_2979_: f32;
    var phi_2980_: f32;
    var phi_3039_: f32;
    var phi_3050_: f32;
    var phi_3168_: bool;
    var phi_3174_: f32;
    var phi_3175_: f32;
    var phi_3116_: f32;
    var phi_3117_: f32;
    var phi_3176_: f32;
    var phi_3187_: f32;
    var phi_3305_: bool;
    var phi_3311_: f32;
    var phi_3312_: f32;
    var phi_3253_: f32;
    var phi_3254_: f32;
    var phi_3313_: f32;
    var phi_3324_: f32;
    var phi_3441_: bool;
    var phi_3447_: f32;
    var phi_3448_: f32;
    var phi_3389_: f32;
    var phi_3390_: f32;
    var phi_3449_: f32;
    var phi_3463_: f32;
    var phi_3464_: f32;
    var phi_3481_: f32;
    var phi_3482_: f32;
    var phi_3483_: f32;
    var phi_3501_: bool;
    var phi_3503_: bool;
    var phi_3504_: bool;
    var phi_3522_: f32;
    var phi_3533_: f32;
    var phi_3651_: bool;
    var phi_3657_: f32;
    var phi_3658_: f32;
    var phi_3599_: f32;
    var phi_3600_: f32;
    var phi_3659_: f32;
    var phi_3777_: bool;
    var phi_3783_: f32;
    var phi_3784_: f32;
    var phi_3725_: f32;
    var phi_3726_: f32;
    var phi_3785_: f32;
    var phi_3944_: bool;
    var phi_3950_: f32;
    var phi_3951_: f32;
    var phi_3892_: f32;
    var phi_3893_: f32;
    var phi_3952_: f32;
    var phi_4080_: bool;
    var phi_4086_: f32;
    var phi_4087_: f32;
    var phi_4028_: f32;
    var phi_4029_: f32;
    var phi_4088_: f32;
    var phi_4118_: type_25_;
    var phi_4129_: f32;
    var phi_4140_: f32;
    var phi_4286_: type_25_;
    var phi_4287_: type_25_;
    var phi_4393_: type_25_;
    var phi_4395_: u32;
    var phi_4398_: type_25_;
    var phi_4498_: type_25_;
    var phi_4500_: type_25_;
    var phi_4501_: bool;
    var phi_4505_: type_25_;
    var phi_4558_: type_25_;
    var phi_4396_: u32;
    var phi_4399_: type_25_;
    var phi_19402_: bool;
    var phi_4622_: array<f32, 2>;
    var phi_4645_: array<f32, 2>;
    var phi_4703_: u32;
    var phi_4704_: u32;
    var phi_4747_: bool;
    var phi_4764_: bool;
    var phi_4786_: vec4<f32>;
    var phi_4798_: vec4<f32>;
    var phi_4818_: bool;
    var phi_4834_: vec4<f32>;
    var phi_4851_: bool;
    var phi_4867_: vec4<f32>;
    var phi_4868_: vec4<f32>;
    var phi_4869_: vec4<f32>;
    var phi_4883_: f32;
    var phi_4894_: f32;
    var phi_5012_: bool;
    var phi_5018_: f32;
    var phi_5019_: f32;
    var phi_4960_: f32;
    var phi_4961_: f32;
    var phi_5020_: f32;
    var phi_5138_: bool;
    var phi_5144_: f32;
    var phi_5145_: f32;
    var phi_5086_: f32;
    var phi_5087_: f32;
    var phi_5146_: f32;
    var phi_5305_: bool;
    var phi_5311_: f32;
    var phi_5312_: f32;
    var phi_5253_: f32;
    var phi_5254_: f32;
    var phi_5313_: f32;
    var phi_5441_: bool;
    var phi_5447_: f32;
    var phi_5448_: f32;
    var phi_5389_: f32;
    var phi_5390_: f32;
    var phi_5449_: f32;
    var phi_5479_: type_25_;
    var phi_5490_: f32;
    var phi_5501_: f32;
    var phi_5647_: type_25_;
    var phi_5648_: type_25_;
    var phi_5754_: type_25_;
    var phi_5756_: u32;
    var phi_5759_: type_25_;
    var phi_5859_: type_25_;
    var phi_5861_: type_25_;
    var phi_5862_: bool;
    var phi_5866_: type_25_;
    var phi_5919_: type_25_;
    var phi_5757_: u32;
    var phi_5760_: type_25_;
    var phi_19695_: bool;
    var phi_5983_: array<f32, 2>;
    var phi_6006_: array<f32, 2>;
    var phi_6064_: u32;
    var phi_6065_: u32;
    var phi_6108_: bool;
    var phi_6125_: bool;
    var phi_6147_: vec4<f32>;
    var phi_6159_: vec4<f32>;
    var phi_6179_: bool;
    var phi_6195_: vec4<f32>;
    var phi_6212_: bool;
    var phi_6228_: vec4<f32>;
    var phi_6229_: vec4<f32>;
    var phi_6230_: vec4<f32>;
    var phi_19818_: bool;
    var phi_6231_: vec4<f32>;
    var phi_6232_: vec4<f32>;
    var phi_6233_: vec4<f32>;
    var phi_6234_: vec4<f32>;
    var phi_19817_: bool;
    var phi_6235_: vec4<f32>;
    var phi_6236_: vec4<f32>;
    var phi_6237_: vec4<f32>;
    var phi_6238_: vec4<f32>;
    var phi_6239_: vec4<f32>;
    var phi_6240_: vec4<f32>;
    var phi_6241_: vec4<f32>;
    var phi_6242_: vec4<f32>;
    var phi_19816_: bool;
    var phi_6243_: vec4<f32>;
    var phi_6244_: vec4<f32>;
    var phi_6245_: vec4<f32>;
    var phi_6246_: vec4<f32>;
    var phi_6247_: vec4<f32>;
    var phi_6248_: vec4<f32>;
    var phi_6249_: vec4<f32>;
    var phi_6250_: vec4<f32>;
    var phi_6251_: bool;
    var phi_6599_: f32;
    var phi_6610_: f32;
    var phi_6622_: f32;
    var phi_6633_: f32;
    var phi_6646_: f32;
    var phi_6651_: f32;
    var phi_6656_: f32;
    var phi_6661_: f32;
    var phi_6686_: f32;
    var phi_6687_: f32;
    var phi_6688_: f32;
    var phi_6689_: f32;
    var phi_6690_: f32;
    var phi_6691_: f32;
    var phi_6692_: f32;
    var phi_6693_: f32;
    var phi_6722_: f32;
    var phi_6725_: f32;
    var phi_6727_: f32;
    var phi_6729_: f32;
    var phi_6731_: u32;
    var phi_6733_: f32;
    var phi_6735_: f32;
    var phi_6737_: f32;
    var phi_6739_: f32;
    var phi_6800_: f32;
    var phi_6801_: f32;
    var phi_6802_: f32;
    var phi_6803_: f32;
    var phi_6723_: f32;
    var phi_6726_: f32;
    var phi_6728_: f32;
    var phi_6730_: f32;
    var phi_6732_: u32;
    var phi_6734_: f32;
    var phi_6736_: f32;
    var phi_6738_: f32;
    var phi_6740_: f32;
    var phi_19802_: bool;
    var phi_6883_: array<f32, 2>;
    var phi_6884_: array<f32, 2>;
    var phi_6894_: u32;
    var phi_6977_: vec4<f32>;
    var phi_6989_: vec4<f32>;
    var phi_7001_: vec4<f32>;
    var phi_7013_: vec4<f32>;
    var phi_7033_: bool;
    var phi_7049_: vec4<f32>;
    var phi_7066_: bool;
    var phi_7082_: vec4<f32>;
    var phi_7099_: bool;
    var phi_7115_: vec4<f32>;
    var phi_7132_: bool;
    var phi_7148_: vec4<f32>;
    var phi_7149_: vec4<f32>;
    var phi_7150_: vec4<f32>;
    var phi_7151_: vec4<f32>;
    var phi_7152_: vec4<f32>;
    var phi_6284_: f32;
    var phi_6295_: f32;
    var phi_6308_: f32;
    var phi_6313_: f32;
    var phi_6330_: f32;
    var phi_6331_: f32;
    var phi_6332_: f32;
    var phi_6333_: f32;
    var phi_6348_: f32;
    var phi_6351_: f32;
    var phi_6353_: f32;
    var phi_6355_: f32;
    var phi_6357_: u32;
    var phi_6359_: f32;
    var phi_6361_: f32;
    var phi_6398_: f32;
    var phi_6399_: f32;
    var phi_6349_: f32;
    var phi_6352_: f32;
    var phi_6354_: f32;
    var phi_6356_: f32;
    var phi_6358_: u32;
    var phi_6360_: f32;
    var phi_6362_: f32;
    var phi_19839_: bool;
    var phi_6448_: array<f32, 2>;
    var phi_6458_: u32;
    var phi_6505_: vec4<f32>;
    var phi_6517_: vec4<f32>;
    var phi_6537_: bool;
    var phi_6553_: vec4<f32>;
    var phi_6570_: bool;
    var phi_6586_: vec4<f32>;
    var phi_6587_: vec4<f32>;
    var phi_6588_: vec4<f32>;
    var phi_19852_: bool;
    var phi_7153_: vec4<f32>;
    var phi_7154_: vec4<f32>;
    var phi_7155_: vec4<f32>;
    var phi_7156_: vec4<f32>;
    var phi_7157_: vec4<f32>;
    var phi_7158_: vec4<f32>;
    var phi_7159_: vec4<f32>;
    var phi_7160_: vec4<f32>;
    var phi_19851_: bool;
    var phi_7161_: vec4<f32>;
    var phi_7162_: vec4<f32>;
    var phi_7163_: vec4<f32>;
    var phi_7164_: vec4<f32>;
    var phi_7165_: vec4<f32>;
    var phi_7166_: vec4<f32>;
    var phi_7167_: vec4<f32>;
    var phi_7168_: vec4<f32>;
    var phi_19850_: bool;
    var phi_2744_: vec4<f32>;
    var phi_2747_: vec4<f32>;
    var phi_2749_: vec4<f32>;
    var phi_2751_: vec4<f32>;
    var phi_2753_: vec4<f32>;
    var phi_2755_: vec4<f32>;
    var phi_2757_: vec4<f32>;
    var phi_2759_: vec4<f32>;
    var phi_2761_: u32;
    var phi_19849_: bool;
    var phi_7274_: vec4<f32>;
    var phi_7290_: vec4<f32>;
    var phi_7291_: vec4<f32>;
    var local_2_: vec4<f32>;
    var local_3_: vec4<f32>;
    var local_4_: vec4<f32>;
    var local_5_: vec4<f32>;
    var local_6_: vec4<f32>;
    var local_7_: vec4<f32>;
    var local_8_: vec4<f32>;
    var local_9_: vec4<f32>;
    var phi_7346_: bool;
    var phi_7362_: bool;
    var phi_7378_: bool;
    var phi_7394_: bool;
    var local_10_: vec4<f32>;
    var local_11_: vec4<f32>;
    var local_12_: vec4<f32>;
    var local_13_: vec4<f32>;
    var local_14_: vec4<f32>;
    var local_15_: vec4<f32>;
    var local_16_: vec4<f32>;
    var local_17_: vec4<f32>;
    var phi_7457_: bool;
    var phi_7473_: bool;
    var phi_7489_: bool;
    var phi_7505_: bool;
    var phi_7512_: vec4<f32>;
    var phi_7523_: bool;
    var phi_7539_: bool;
    var phi_7555_: bool;
    var phi_7571_: bool;
    var phi_7658_: bool;
    var phi_7675_: bool;
    var phi_7692_: bool;
    var phi_7709_: bool;
    var phi_7725_: bool;
    var phi_7741_: bool;
    var phi_7757_: bool;
    var phi_7773_: bool;
    var phi_7833_: bool;
    var phi_7849_: bool;
    var phi_7865_: bool;
    var phi_7881_: bool;
    var phi_7897_: bool;
    var phi_7913_: bool;
    var phi_7929_: bool;
    var phi_7945_: bool;
    var phi_8005_: bool;
    var phi_8021_: bool;
    var phi_8037_: bool;
    var phi_8053_: bool;
    var phi_8064_: bool;
    var phi_8181_: bool;
    var phi_8187_: f32;
    var phi_8188_: f32;
    var phi_8129_: f32;
    var phi_8130_: f32;
    var phi_8189_: f32;
    var phi_8232_: f32;
    var phi_8419_: type_31_;
    var local_18_: vec4<f32>;
    var local_19_: vec4<f32>;
    var local_20_: vec4<f32>;
    var local_21_: vec4<f32>;
    var local_22_: vec4<f32>;
    var local_23_: vec4<f32>;
    var local_24_: vec4<f32>;
    var local_25_: vec4<f32>;
    var phi_8544_: vec4<f32>;
    var phi_8545_: vec4<f32>;
    var phi_8546_: vec4<f32>;
    var phi_8564_: vec4<f32>;
    var phi_8579_: vec4<f32>;
    var phi_8597_: vec4<f32>;
    var phi_8625_: vec4<f32>;
    var phi_8641_: vec4<f32>;
    var phi_8642_: vec4<f32>;
    var phi_8643_: vec4<f32>;
    var phi_8644_: vec4<f32>;
    var phi_8645_: vec4<f32>;
    var phi_8646_: vec4<f32>;
    var phi_7190_: vec4<f32>;
    var phi_7203_: vec4<f32>;
    var phi_7216_: vec4<f32>;
    var phi_7232_: vec4<f32>;
    var phi_7245_: vec4<f32>;
    var phi_7258_: vec4<f32>;
    var phi_7259_: vec4<f32>;
    var phi_7260_: vec4<f32>;
    var phi_7261_: vec4<f32>;
    var phi_8647_: vec4<f32>;
    var phi_8648_: vec4<f32>;
    var phi_8649_: vec4<f32>;
    var phi_8650_: vec4<f32>;
    var phi_8651_: vec4<f32>;
    var phi_8652_: vec4<f32>;
    var phi_8653_: vec4<f32>;
    var phi_8654_: vec4<f32>;
    var phi_8655_: vec4<f32>;
    var phi_8656_: f32;
    var phi_8657_: array<vec4<f32>, 4>;
    var phi_8658_: vec4<f32>;
    var phi_8659_: vec4<f32>;
    var phi_8660_: vec4<f32>;
    var phi_8661_: vec4<f32>;
    var phi_8662_: vec4<f32>;
    var phi_8663_: vec4<f32>;
    var phi_8664_: vec4<f32>;
    var phi_8665_: vec4<f32>;
    var phi_8666_: vec4<f32>;
    var phi_8667_: vec4<f32>;
    var phi_8668_: vec4<f32>;
    var phi_8669_: f32;
    var phi_8670_: array<vec4<f32>, 4>;
    var phi_8671_: vec4<f32>;
    var phi_8672_: vec4<f32>;
    var phi_19952_: bool;
    var phi_8674_: vec4<f32>;
    var phi_8677_: vec4<f32>;
    var phi_8679_: vec4<f32>;
    var phi_8681_: vec4<f32>;
    var phi_8683_: vec4<f32>;
    var phi_8685_: vec4<f32>;
    var phi_8687_: vec4<f32>;
    var phi_8689_: vec4<f32>;
    var phi_8691_: vec4<f32>;
    var phi_8693_: vec4<f32>;
    var phi_8695_: vec4<f32>;
    var phi_8697_: u32;
    var phi_8715_: f32;
    var phi_8832_: bool;
    var phi_8838_: f32;
    var phi_8839_: f32;
    var phi_8780_: f32;
    var phi_8781_: f32;
    var phi_8840_: f32;
    var phi_8851_: f32;
    var phi_8968_: bool;
    var phi_8974_: f32;
    var phi_8975_: f32;
    var phi_8916_: f32;
    var phi_8917_: f32;
    var phi_8976_: f32;
    var phi_8987_: f32;
    var phi_9105_: bool;
    var phi_9111_: f32;
    var phi_9112_: f32;
    var phi_9053_: f32;
    var phi_9054_: f32;
    var phi_9113_: f32;
    var phi_9124_: f32;
    var phi_9242_: bool;
    var phi_9248_: f32;
    var phi_9249_: f32;
    var phi_9190_: f32;
    var phi_9191_: f32;
    var phi_9250_: f32;
    var phi_9261_: f32;
    var phi_9378_: bool;
    var phi_9384_: f32;
    var phi_9385_: f32;
    var phi_9326_: f32;
    var phi_9327_: f32;
    var phi_9386_: f32;
    var phi_9400_: f32;
    var phi_9401_: f32;
    var phi_9415_: f32;
    var phi_9416_: f32;
    var phi_9534_: bool;
    var phi_9540_: f32;
    var phi_9541_: f32;
    var phi_9482_: f32;
    var phi_9483_: f32;
    var phi_9542_: f32;
    var phi_9660_: bool;
    var phi_9666_: f32;
    var phi_9667_: f32;
    var phi_9608_: f32;
    var phi_9609_: f32;
    var phi_9668_: f32;
    var phi_9677_: bool;
    var phi_9714_: bool;
    var phi_9831_: bool;
    var phi_9837_: f32;
    var phi_9838_: f32;
    var phi_9779_: f32;
    var phi_9780_: f32;
    var phi_9839_: f32;
    var phi_9852_: bool;
    var phi_9969_: bool;
    var phi_9975_: f32;
    var phi_9976_: f32;
    var phi_9917_: f32;
    var phi_9918_: f32;
    var phi_9977_: f32;
    var phi_10007_: f32;
    var phi_10018_: f32;
    var phi_10029_: f32;
    var phi_10048_: type_25_;
    var phi_10075_: vec4<f32>;
    var phi_10079_: array<f32, 2>;
    var phi_10224_: type_25_;
    var phi_10225_: type_25_;
    var phi_10331_: type_25_;
    var phi_10333_: u32;
    var phi_10336_: type_25_;
    var phi_10437_: type_25_;
    var phi_10439_: type_25_;
    var phi_10440_: bool;
    var phi_10444_: type_25_;
    var phi_10497_: type_25_;
    var phi_10334_: u32;
    var phi_10337_: type_25_;
    var phi_19885_: bool;
    var phi_10555_: type_25_;
    var phi_10606_: type_25_;
    var phi_10717_: f32;
    var local_26_: vec4<f32>;
    var local_27_: vec4<f32>;
    var local_28_: vec4<f32>;
    var local_29_: vec4<f32>;
    var phi_10728_: f32;
    var local_30_: vec4<f32>;
    var local_31_: vec4<f32>;
    var local_32_: vec4<f32>;
    var local_33_: vec4<f32>;
    var phi_10739_: f32;
    var phi_10750_: f32;
    var phi_10761_: f32;
    var phi_10772_: f32;
    var phi_10830_: f32;
    var phi_10835_: f32;
    var phi_10844_: type_22_;
    var phi_10864_: vec4<f32>;
    var phi_10876_: vec4<f32>;
    var phi_10888_: vec4<f32>;
    var phi_10908_: vec4<f32>;
    var phi_10928_: vec4<f32>;
    var phi_10948_: vec4<f32>;
    var phi_10968_: vec4<f32>;
    var phi_10988_: vec4<f32>;
    var phi_10989_: vec4<f32>;
    var phi_10990_: vec4<f32>;
    var phi_10991_: vec4<f32>;
    var phi_10992_: vec4<f32>;
    var phi_10993_: vec4<f32>;
    var phi_10994_: vec4<f32>;
    var phi_10995_: vec4<f32>;
    var phi_10996_: vec4<f32>;
    var phi_10997_: vec4<f32>;
    var phi_10998_: vec4<f32>;
    var phi_10999_: vec4<f32>;
    var phi_11000_: vec4<f32>;
    var phi_11001_: vec4<f32>;
    var phi_11002_: vec4<f32>;
    var phi_11003_: vec4<f32>;
    var phi_11004_: vec4<f32>;
    var phi_11021_: f32;
    var phi_11022_: f32;
    var phi_11036_: f32;
    var phi_11037_: f32;
    var phi_11155_: bool;
    var phi_11161_: f32;
    var phi_11162_: f32;
    var phi_11103_: f32;
    var phi_11104_: f32;
    var phi_11163_: f32;
    var phi_11281_: bool;
    var phi_11287_: f32;
    var phi_11288_: f32;
    var phi_11229_: f32;
    var phi_11230_: f32;
    var phi_11289_: f32;
    var phi_11298_: bool;
    var phi_11335_: bool;
    var phi_11452_: bool;
    var phi_11458_: f32;
    var phi_11459_: f32;
    var phi_11400_: f32;
    var phi_11401_: f32;
    var phi_11460_: f32;
    var phi_11473_: bool;
    var phi_11590_: bool;
    var phi_11596_: f32;
    var phi_11597_: f32;
    var phi_11538_: f32;
    var phi_11539_: f32;
    var phi_11598_: f32;
    var phi_11628_: f32;
    var phi_11639_: f32;
    var phi_11650_: f32;
    var phi_11669_: type_25_;
    var phi_11696_: vec4<f32>;
    var phi_11700_: array<f32, 2>;
    var phi_11845_: type_25_;
    var phi_11846_: type_25_;
    var phi_11952_: type_25_;
    var phi_11954_: u32;
    var phi_11957_: type_25_;
    var phi_12058_: type_25_;
    var phi_12060_: type_25_;
    var phi_12061_: bool;
    var phi_12065_: type_25_;
    var phi_12118_: type_25_;
    var phi_11955_: u32;
    var phi_11958_: type_25_;
    var phi_20175_: bool;
    var phi_12176_: type_25_;
    var phi_12227_: type_25_;
    var phi_12338_: f32;
    var local_34_: vec4<f32>;
    var local_35_: vec4<f32>;
    var local_36_: vec4<f32>;
    var local_37_: vec4<f32>;
    var phi_12349_: f32;
    var local_38_: vec4<f32>;
    var local_39_: vec4<f32>;
    var local_40_: vec4<f32>;
    var local_41_: vec4<f32>;
    var phi_12360_: f32;
    var phi_12371_: f32;
    var phi_12382_: f32;
    var phi_12393_: f32;
    var phi_12451_: f32;
    var phi_12456_: f32;
    var phi_12465_: type_22_;
    var phi_12485_: vec4<f32>;
    var phi_12497_: vec4<f32>;
    var phi_12509_: vec4<f32>;
    var phi_12529_: vec4<f32>;
    var phi_12549_: vec4<f32>;
    var phi_12569_: vec4<f32>;
    var phi_12589_: vec4<f32>;
    var phi_12609_: vec4<f32>;
    var phi_12610_: vec4<f32>;
    var phi_12611_: vec4<f32>;
    var phi_12612_: vec4<f32>;
    var phi_12613_: vec4<f32>;
    var phi_12614_: vec4<f32>;
    var phi_12615_: vec4<f32>;
    var phi_12616_: vec4<f32>;
    var phi_12617_: vec4<f32>;
    var phi_12618_: vec4<f32>;
    var phi_12619_: vec4<f32>;
    var phi_12620_: vec4<f32>;
    var phi_12621_: vec4<f32>;
    var phi_12622_: vec4<f32>;
    var phi_12623_: vec4<f32>;
    var phi_12624_: vec4<f32>;
    var phi_12625_: vec4<f32>;
    var phi_20298_: bool;
    var phi_12626_: vec4<f32>;
    var phi_12627_: vec4<f32>;
    var phi_12628_: vec4<f32>;
    var phi_12629_: vec4<f32>;
    var phi_12630_: vec4<f32>;
    var phi_12631_: vec4<f32>;
    var phi_12632_: vec4<f32>;
    var phi_12633_: vec4<f32>;
    var phi_20297_: bool;
    var phi_8675_: vec4<f32>;
    var phi_8678_: vec4<f32>;
    var phi_8680_: vec4<f32>;
    var phi_8682_: vec4<f32>;
    var phi_8684_: vec4<f32>;
    var phi_8686_: vec4<f32>;
    var phi_8688_: vec4<f32>;
    var phi_8690_: vec4<f32>;
    var phi_8692_: vec4<f32>;
    var phi_8694_: vec4<f32>;
    var phi_8696_: vec4<f32>;
    var phi_8698_: u32;
    var phi_20296_: bool;
    var local_42_: vec4<f32>;
    var phi_13188_: bool;
    var local_43_: vec4<f32>;
    var phi_13205_: bool;
    var local_44_: vec4<f32>;
    var phi_13222_: bool;
    var local_45_: vec4<f32>;
    var phi_13239_: bool;
    var local_46_: vec4<f32>;
    var phi_13271_: bool;
    var local_47_: vec4<f32>;
    var phi_13288_: bool;
    var local_48_: vec4<f32>;
    var phi_13305_: bool;
    var local_49_: vec4<f32>;
    var phi_13322_: bool;
    var phi_12810_: bool;
    var phi_12827_: bool;
    var phi_12844_: bool;
    var phi_12861_: bool;
    var phi_12878_: bool;
    var phi_12895_: bool;
    var local_50_: vec4<f32>;
    var local_51_: vec4<f32>;
    var local_52_: vec4<f32>;
    var local_53_: vec4<f32>;
    var local_54_: vec4<f32>;
    var local_55_: vec4<f32>;
    var local_56_: vec4<f32>;
    var local_57_: vec4<f32>;
    var phi_13015_: bool;
    var phi_13033_: bool;
    var phi_13051_: bool;
    var phi_13069_: bool;
    var phi_13088_: bool;
    var phi_13106_: bool;
    var phi_12661_: bool;
    var phi_12678_: bool;
    var phi_12695_: bool;
    var local_58_: vec4<f32>;
    var local_59_: vec4<f32>;
    var local_60_: vec4<f32>;
    var local_61_: vec4<f32>;
    var phi_12726_: bool;
    var phi_12757_: bool;
    var phi_12788_: bool;
    var local_62_: vec4<f32>;
    var local_63_: vec4<f32>;
    var local_64_: vec4<f32>;
    var phi_13144_: type_32_;
    var phi_13339_: vec4<f32>;
    var phi_13340_: vec4<f32>;
    var phi_13341_: vec4<f32>;
    var phi_13342_: vec4<f32>;
    var phi_13343_: vec4<f32>;
    var phi_13344_: vec4<f32>;
    var local_65_: vec4<f32>;
    var phi_13524_: bool;
    var local_66_: vec4<f32>;
    var phi_13541_: bool;
    var local_67_: vec4<f32>;
    var phi_13558_: bool;
    var local_68_: vec4<f32>;
    var phi_13575_: bool;
    var local_69_: vec4<f32>;
    var phi_13604_: bool;
    var local_70_: vec4<f32>;
    var phi_13621_: bool;
    var local_71_: vec4<f32>;
    var phi_13638_: bool;
    var local_72_: vec4<f32>;
    var phi_13655_: bool;
    var local_73_: vec4<f32>;
    var phi_13684_: bool;
    var local_74_: vec4<f32>;
    var phi_13701_: bool;
    var local_75_: vec4<f32>;
    var phi_13718_: bool;
    var local_76_: vec4<f32>;
    var phi_13735_: bool;
    var local_77_: vec4<f32>;
    var phi_13764_: bool;
    var local_78_: vec4<f32>;
    var phi_13781_: bool;
    var local_79_: vec4<f32>;
    var phi_13798_: bool;
    var local_80_: vec4<f32>;
    var phi_13815_: bool;
    var local_81_: vec4<f32>;
    var phi_13365_: bool;
    var local_82_: vec4<f32>;
    var phi_13382_: bool;
    var local_83_: vec4<f32>;
    var phi_13399_: bool;
    var local_84_: vec4<f32>;
    var phi_13416_: bool;
    var local_85_: vec4<f32>;
    var phi_13445_: bool;
    var local_86_: vec4<f32>;
    var phi_13462_: bool;
    var local_87_: vec4<f32>;
    var phi_13479_: bool;
    var local_88_: vec4<f32>;
    var phi_13496_: bool;
    var phi_13832_: vec4<f32>;
    var phi_13833_: vec4<f32>;
    var phi_13834_: vec4<f32>;
    var phi_13835_: vec4<f32>;
    var phi_13836_: vec4<f32>;
    var phi_13837_: vec4<f32>;
    var local_89_: vec4<f32>;
    var local_90_: vec4<f32>;
    var local_91_: vec4<f32>;
    var local_92_: vec4<f32>;
    var phi_13857_: bool;
    var phi_13873_: bool;
    var phi_13889_: bool;
    var phi_13905_: bool;
    var phi_13920_: array<f32, 4>;
    var phi_13953_: u32;
    var phi_13954_: u32;
    var phi_20325_: bool;
    var phi_14054_: bool;
    var phi_14072_: bool;
    var phi_14090_: bool;
    var phi_14108_: bool;
    var local_93_: vec4<f32>;
    var local_94_: vec4<f32>;
    var local_95_: vec4<f32>;
    var local_96_: vec4<f32>;
    var phi_14145_: bool;
    var phi_14161_: bool;
    var phi_14177_: bool;
    var phi_14193_: bool;
    var phi_14208_: array<f32, 4>;
    var phi_14241_: u32;
    var phi_14242_: u32;
    var phi_20455_: bool;
    var phi_14342_: bool;
    var phi_14360_: bool;
    var phi_14378_: bool;
    var phi_14396_: bool;
    var local_97_: vec4<f32>;
    var local_98_: vec4<f32>;
    var local_99_: vec4<f32>;
    var local_100_: vec4<f32>;
    var phi_14436_: bool;
    var phi_14452_: bool;
    var phi_14468_: bool;
    var phi_14484_: bool;
    var phi_14499_: array<f32, 4>;
    var phi_14532_: u32;
    var phi_14533_: u32;
    var phi_20478_: bool;
    var phi_14633_: bool;
    var phi_14651_: bool;
    var phi_14669_: bool;
    var phi_14687_: bool;
    var local_101_: vec4<f32>;
    var local_102_: vec4<f32>;
    var local_103_: vec4<f32>;
    var local_104_: vec4<f32>;
    var phi_14724_: bool;
    var phi_14740_: bool;
    var phi_14756_: bool;
    var phi_14772_: bool;
    var phi_14787_: array<f32, 4>;
    var phi_14820_: u32;
    var phi_14821_: u32;
    var phi_20501_: bool;
    var phi_14921_: bool;
    var phi_14939_: bool;
    var phi_14957_: bool;
    var phi_14975_: bool;
    var local_105_: vec4<f32>;
    var local_106_: vec4<f32>;
    var local_107_: vec4<f32>;
    var local_108_: vec4<f32>;
    var phi_15012_: bool;
    var phi_15028_: bool;
    var phi_15044_: bool;
    var phi_15060_: bool;
    var phi_15075_: array<f32, 4>;
    var phi_15108_: u32;
    var phi_15109_: u32;
    var phi_20524_: bool;
    var phi_15209_: bool;
    var phi_15227_: bool;
    var phi_15245_: bool;
    var phi_15263_: bool;
    var phi_20560_: bool;
    var phi_15304_: bool;
    var phi_15320_: bool;
    var phi_15336_: bool;
    var phi_15352_: bool;
    var phi_15367_: array<f32, 4>;
    var phi_15400_: u32;
    var phi_15401_: u32;
    var phi_20547_: bool;
    var phi_15501_: bool;
    var phi_15519_: bool;
    var phi_15537_: bool;
    var phi_15555_: bool;
    var phi_15592_: bool;
    var phi_15608_: bool;
    var phi_15624_: bool;
    var phi_15640_: bool;
    var phi_15655_: array<f32, 4>;
    var phi_15688_: u32;
    var phi_15689_: u32;
    var phi_20571_: bool;
    var phi_15789_: bool;
    var phi_15807_: bool;
    var phi_15825_: bool;
    var phi_15843_: bool;
    var phi_15880_: bool;
    var phi_15896_: bool;
    var phi_15912_: bool;
    var phi_15928_: bool;
    var phi_15943_: array<f32, 4>;
    var phi_15976_: u32;
    var phi_15977_: u32;
    var phi_20594_: bool;
    var phi_16077_: bool;
    var phi_16095_: bool;
    var phi_16113_: bool;
    var phi_16131_: bool;
    var phi_16169_: bool;
    var phi_16185_: bool;
    var phi_16201_: bool;
    var phi_16217_: bool;
    var phi_16232_: array<f32, 4>;
    var phi_16265_: u32;
    var phi_16266_: u32;
    var phi_20617_: bool;
    var phi_16366_: bool;
    var phi_16384_: bool;
    var phi_16402_: bool;
    var phi_16420_: bool;
    var phi_16458_: bool;
    var phi_16474_: bool;
    var phi_16490_: bool;
    var phi_16506_: bool;
    var phi_16521_: array<f32, 4>;
    var phi_16554_: u32;
    var phi_16555_: u32;
    var phi_20640_: bool;
    var phi_16655_: bool;
    var phi_16673_: bool;
    var phi_16691_: bool;
    var phi_16709_: bool;
    var phi_16747_: bool;
    var phi_16763_: bool;
    var phi_16779_: bool;
    var phi_16795_: bool;
    var phi_16810_: array<f32, 4>;
    var phi_16843_: u32;
    var phi_16844_: u32;
    var phi_20663_: bool;
    var phi_16944_: bool;
    var phi_16962_: bool;
    var phi_16980_: bool;
    var phi_16998_: bool;
    var phi_17036_: bool;
    var phi_17052_: bool;
    var phi_17068_: bool;
    var phi_17084_: bool;
    var phi_17099_: array<f32, 4>;
    var phi_17132_: u32;
    var phi_17133_: u32;
    var phi_20686_: bool;
    var phi_17233_: bool;
    var phi_17251_: bool;
    var phi_17269_: bool;
    var phi_17287_: bool;
    var phi_17320_: bool;
    var phi_17383_: array<f32, 4>;
    var phi_17416_: u32;
    var phi_17417_: u32;
    var phi_20709_: bool;
    var phi_17517_: bool;
    var phi_17535_: bool;
    var phi_17553_: bool;
    var phi_17571_: bool;
    var phi_20745_: bool;
    var phi_17612_: bool;
    var phi_17628_: bool;
    var phi_17644_: bool;
    var phi_17660_: bool;
    var phi_17675_: array<f32, 4>;
    var phi_17708_: u32;
    var phi_17709_: u32;
    var phi_20732_: bool;
    var phi_17809_: bool;
    var phi_17827_: bool;
    var phi_17845_: bool;
    var phi_17863_: bool;
    var phi_17900_: bool;
    var phi_17916_: bool;
    var phi_17932_: bool;
    var phi_17948_: bool;
    var phi_17963_: array<f32, 4>;
    var phi_17996_: u32;
    var phi_17997_: u32;
    var phi_20756_: bool;
    var phi_18097_: bool;
    var phi_18115_: bool;
    var phi_18133_: bool;
    var phi_18151_: bool;
    var phi_18188_: bool;
    var phi_18204_: bool;
    var phi_18220_: bool;
    var phi_18236_: bool;
    var phi_18251_: array<f32, 4>;
    var phi_18284_: u32;
    var phi_18285_: u32;
    var phi_20779_: bool;
    var phi_18385_: bool;
    var phi_18403_: bool;
    var phi_18421_: bool;
    var phi_18439_: bool;
    var phi_18476_: bool;
    var phi_18492_: bool;
    var phi_18508_: bool;
    var phi_18524_: bool;
    var phi_18539_: array<f32, 4>;
    var phi_18572_: u32;
    var phi_18573_: u32;
    var phi_20802_: bool;
    var phi_18673_: bool;
    var phi_18691_: bool;
    var phi_18709_: bool;
    var phi_18727_: bool;
    var phi_18764_: bool;
    var phi_18780_: bool;
    var phi_18796_: bool;
    var phi_18812_: bool;
    var phi_18827_: array<f32, 4>;
    var phi_18860_: u32;
    var phi_18861_: u32;
    var phi_20825_: bool;
    var phi_18961_: bool;
    var phi_18979_: bool;
    var phi_18997_: bool;
    var phi_19015_: bool;
    var phi_19052_: bool;
    var phi_19068_: bool;
    var phi_19084_: bool;
    var phi_19100_: bool;
    var phi_19115_: array<f32, 4>;
    var phi_19148_: u32;
    var phi_19149_: u32;
    var phi_20848_: bool;
    var phi_19249_: bool;
    var phi_19267_: bool;
    var phi_19285_: bool;
    var phi_19303_: bool;
    var phi_193_: vec4<f32>;
    var phi_206_: vec4<f32>;
    var phi_219_: vec4<f32>;
    var phi_232_: vec4<f32>;
    var phi_245_: vec4<f32>;
    var phi_258_: vec4<f32>;
    var phi_271_: vec4<f32>;
    var phi_284_: vec4<f32>;
    var phi_20878_: bool;
    var phi_290_: vec4<f32>;
    var phi_293_: vec4<f32>;
    var phi_295_: vec4<f32>;
    var phi_297_: vec4<f32>;
    var phi_299_: u32;
    var phi_20877_: bool;
    var phi_308_: vec4<f32>;
    var phi_311_: vec4<f32>;
    var phi_313_: vec4<f32>;
    var phi_315_: vec4<f32>;
    var phi_317_: u32;
    var phi_359_: u32;
    var phi_394_: vec4<f32>;
    var phi_407_: vec4<f32>;
    var phi_360_: u32;
    var phi_20871_: bool;
    var phi_616_: f32;
    var phi_627_: f32;
    var phi_593_: f32;
    var phi_604_: f32;
    var phi_629_: array<f32, 2>;
    var phi_754_: type_25_;
    var phi_755_: type_25_;
    var phi_861_: type_25_;
    var phi_863_: u32;
    var phi_866_: type_25_;
    var phi_967_: type_25_;
    var phi_969_: type_25_;
    var phi_970_: bool;
    var phi_974_: type_25_;
    var phi_1027_: type_25_;
    var phi_864_: u32;
    var phi_867_: type_25_;
    var phi_20888_: bool;
    var phi_1085_: type_25_;
    var phi_1136_: type_25_;
    var phi_1293_: u32;
    var phi_1352_: bool;
    var phi_1376_: bool;
    var phi_1294_: u32;
    var phi_20904_: bool;
    var phi_1478_: bool;
    var phi_1494_: vec4<f32>;
    var phi_1505_: bool;
    var phi_1521_: vec4<f32>;
    var phi_1424_: bool;
    var phi_1440_: vec4<f32>;
    var phi_1451_: bool;
    var phi_1467_: vec4<f32>;
    var phi_1522_: vec4<f32>;
    var phi_1523_: vec4<f32>;
    var phi_1524_: vec4<f32>;
    var phi_1525_: vec4<f32>;
    var phi_1526_: vec4<f32>;
    var phi_1527_: vec4<f32>;
    var phi_1528_: vec4<f32>;
    var phi_1529_: vec4<f32>;
    var phi_20916_: bool;
    var phi_309_: vec4<f32>;
    var phi_312_: vec4<f32>;
    var phi_314_: vec4<f32>;
    var phi_316_: vec4<f32>;
    var phi_318_: u32;
    var phi_20915_: bool;
    var phi_20932_: bool;
    var phi_291_: vec4<f32>;
    var phi_294_: vec4<f32>;
    var phi_296_: vec4<f32>;
    var phi_298_: vec4<f32>;
    var phi_300_: u32;
    var phi_20931_: bool;
    var local_109_: vec4<f32>;
    var local_110_: vec4<f32>;
    var local_111_: vec4<f32>;
    var local_112_: vec4<f32>;
    var local_113_: vec4<f32>;
    var local_114_: vec4<f32>;
    var local_115_: vec4<f32>;
    var local_116_: vec4<f32>;

    switch bitcast<i32>(0u) {
        default: {
            let _e91_ = wg_id_1_;
            let _e92_ = local_id_1_;
            let _e93_ = sg_lid_1_;
            let _e95_ = arrayLength((&inputs.member));
            let _e97_ = arrayLength((&mod_inputs.member));
            let _e99_ = arrayLength((&stage_params.member));
            let _e101_ = arrayLength((&tile_checkpoints.member));
            let _e103_ = arrayLength((&upstream_adjs.member));
            let _e105_ = arrayLength((&downstream_adjs.member));
            let _e107_ = arrayLength((&param_grads.member));
            let _e109_ = arrayLength((&tile_adj_boundaries.member));
            let _e111_ = (_e92_.x & 255u);
            let _e116_ = uniforms.member.member_2_;
            let _e119_ = uniforms.member.member_3_;
            let _e122_ = uniforms.member.member;
            let _e125_ = uniforms.member.member_1_;
            if (_e91_.y >= _e116_) {
            } else {
                if (_e91_.z >= _e119_) {
                } else {
                    if (_e125_ == 0u) {
                    } else {
                        if (_e122_ == 0u) {
                        } else {
                            let _e131_ = ((_e91_.z * _e116_) + _e91_.y);
                            let _e132_ = (_e119_ * _e116_);
                            let _e135_ = uniforms.member.member_7_;
                            let _e137_ = ((_e135_ & 1u) != 0u);
                            let _e140_ = uniforms.member.member_5_;
                            if (_e140_ == 1u) {
                                let _e9477_ = (_e131_ * 8u);
                                let _e9478_ = (_e9477_ < _e109_);
                                if _e9478_ {
                                    if _e9478_ {
                                    } else {
                                        break;
                                    }
                                    let _e9481_ = tile_adj_boundaries.member[_e9477_];
                                    phi_193_ = _e9481_;
                                } else {
                                    phi_193_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9483_ = phi_193_;
                                let _e9484_ = (_e9477_ + 1u);
                                let _e9485_ = (_e9484_ < _e109_);
                                if _e9485_ {
                                    if _e9485_ {
                                    } else {
                                        break;
                                    }
                                    let _e9488_ = tile_adj_boundaries.member[_e9484_];
                                    phi_206_ = _e9488_;
                                } else {
                                    phi_206_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9490_ = phi_206_;
                                let _e9491_ = (_e9477_ + 2u);
                                let _e9492_ = (_e9491_ < _e109_);
                                if _e9492_ {
                                    if _e9492_ {
                                    } else {
                                        break;
                                    }
                                    let _e9495_ = tile_adj_boundaries.member[_e9491_];
                                    phi_219_ = _e9495_;
                                } else {
                                    phi_219_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9497_ = phi_219_;
                                let _e9498_ = (_e9477_ + 3u);
                                let _e9499_ = (_e9498_ < _e109_);
                                if _e9499_ {
                                    if _e9499_ {
                                    } else {
                                        break;
                                    }
                                    let _e9502_ = tile_adj_boundaries.member[_e9498_];
                                    phi_232_ = _e9502_;
                                } else {
                                    phi_232_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9504_ = phi_232_;
                                let _e9505_ = (_e9477_ + 4u);
                                let _e9506_ = (_e9505_ < _e109_);
                                if _e9506_ {
                                    if _e9506_ {
                                    } else {
                                        break;
                                    }
                                    let _e9509_ = tile_adj_boundaries.member[_e9505_];
                                    phi_245_ = _e9509_;
                                } else {
                                    phi_245_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9511_ = phi_245_;
                                let _e9512_ = (_e9477_ + 5u);
                                let _e9513_ = (_e9512_ < _e109_);
                                if _e9513_ {
                                    if _e9513_ {
                                    } else {
                                        break;
                                    }
                                    let _e9516_ = tile_adj_boundaries.member[_e9512_];
                                    phi_258_ = _e9516_;
                                } else {
                                    phi_258_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9518_ = phi_258_;
                                let _e9519_ = (_e9477_ + 6u);
                                let _e9520_ = (_e9519_ < _e109_);
                                if _e9520_ {
                                    if _e9520_ {
                                    } else {
                                        break;
                                    }
                                    let _e9523_ = tile_adj_boundaries.member[_e9519_];
                                    phi_271_ = _e9523_;
                                } else {
                                    phi_271_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9525_ = phi_271_;
                                let _e9526_ = (_e9477_ + 7u);
                                let _e9527_ = (_e9526_ < _e109_);
                                if _e9527_ {
                                    if _e9527_ {
                                    } else {
                                        break;
                                    }
                                    let _e9530_ = tile_adj_boundaries.member[_e9526_];
                                    phi_284_ = _e9530_;
                                } else {
                                    phi_284_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9532_ = phi_284_;
                                phi_20878_ = false;
                                phi_290_ = _e9532_;
                                phi_293_ = _e9525_;
                                phi_295_ = _e9518_;
                                phi_297_ = _e9511_;
                                phi_299_ = 0u;
                                loop {
                                    let _e9535_ = phi_20878_;
                                    let _e9537_ = phi_290_;
                                    let _e9539_ = phi_293_;
                                    let _e9541_ = phi_295_;
                                    let _e9543_ = phi_297_;
                                    let _e9545_ = phi_299_;
                                    local_109_ = _e9543_;
                                    local_110_ = _e9541_;
                                    local_111_ = _e9539_;
                                    local_112_ = _e9537_;
                                    let _e9546_ = (_e9545_ < select(2u, 1u, _e137_));
                                    if _e9546_ {
                                        phi_20877_ = _e9535_;
                                        phi_308_ = _e9537_;
                                        phi_311_ = _e9539_;
                                        phi_313_ = _e9541_;
                                        phi_315_ = _e9543_;
                                        phi_317_ = 0u;
                                        loop {
                                            let _e9548_ = phi_20877_;
                                            let _e9550_ = phi_308_;
                                            let _e9552_ = phi_311_;
                                            let _e9554_ = phi_313_;
                                            let _e9556_ = phi_315_;
                                            let _e9558_ = phi_317_;
                                            local_113_ = _e9550_;
                                            local_114_ = _e9552_;
                                            local_115_ = _e9554_;
                                            local_116_ = _e9556_;
                                            let _e9559_ = (_e9558_ < 4u);
                                            if _e9559_ {
                                                local[0] = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                local[1] = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                local[2] = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                local[3] = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                phi_359_ = 0u;
                                                loop {
                                                    let _e9565_ = phi_359_;
                                                    let _e9566_ = (_e9565_ < 4u);
                                                    if _e9566_ {
                                                        let _e9568_ = ((_e111_ * 4u) + _e9565_);
                                                        if (_e9568_ < _e125_) {
                                                            let _e9578_ = (((_e132_ * 8u) + (((_e131_ * _e125_) + _e9568_) * 16u)) + (((_e9545_ * 4u) + _e9558_) * 2u));
                                                            let _e9579_ = (_e9578_ < _e109_);
                                                            if _e9579_ {
                                                                if _e9579_ {
                                                                } else {
                                                                    phi_20871_ = true;
                                                                    break;
                                                                }
                                                                let _e9582_ = tile_adj_boundaries.member[_e9578_];
                                                                phi_394_ = _e9582_;
                                                            } else {
                                                                phi_394_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e9584_ = phi_394_;
                                                            let _e9585_ = (_e9578_ + 1u);
                                                            let _e9586_ = (_e9585_ < _e109_);
                                                            if _e9586_ {
                                                                if _e9586_ {
                                                                } else {
                                                                    phi_20871_ = true;
                                                                    break;
                                                                }
                                                                let _e9589_ = tile_adj_boundaries.member[_e9585_];
                                                                phi_407_ = _e9589_;
                                                            } else {
                                                                phi_407_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e9591_ = phi_407_;
                                                            if _e9566_ {
                                                            } else {
                                                                phi_20871_ = true;
                                                                break;
                                                            }
                                                            local[_e9565_] = type_25_(_e9584_.x, _e9584_.y, _e9584_.z, _e9584_.w, _e9591_.x, _e9591_.y);
                                                        }
                                                        phi_360_ = (_e9565_ + 1u);
                                                    } else {
                                                        phi_360_ = u32();
                                                    }
                                                    let _e9602_ = phi_360_;
                                                    phi_359_ = _e9602_;
                                                    phi_20871_ = _e9548_;
                                                    if !(_e9566_) {
                                                        break;
                                                    }
                                                }
                                                let _e9605_ = phi_20871_;
                                                phi_20915_ = _e9605_;
                                                if _e9605_ {
                                                    break;
                                                }
                                                let _e9606_ = local[2];
                                                let _e9613_ = local[3];
                                                let _e9622_ = ((_e9606_.member * _e9613_.member) + (_e9606_.member_1_ * _e9613_.member_2_));
                                                let _e9625_ = ((_e9606_.member * _e9613_.member_1_) + (_e9606_.member_1_ * _e9613_.member_3_));
                                                let _e9628_ = ((_e9606_.member_2_ * _e9613_.member) + (_e9606_.member_3_ * _e9613_.member_2_));
                                                let _e9631_ = ((_e9606_.member_2_ * _e9613_.member_1_) + (_e9606_.member_3_ * _e9613_.member_3_));
                                                let _e9635_ = (((_e9606_.member * _e9613_.member_4_) + (_e9606_.member_1_ * _e9613_.member_5_)) + _e9606_.member_4_);
                                                let _e9639_ = (((_e9606_.member_2_ * _e9613_.member_4_) + (_e9606_.member_3_ * _e9613_.member_5_)) + _e9606_.member_5_);
                                                let _e9640_ = local[1];
                                                let _e9649_ = ((_e9640_.member * _e9622_) + (_e9640_.member_1_ * _e9628_));
                                                let _e9652_ = ((_e9640_.member * _e9625_) + (_e9640_.member_1_ * _e9631_));
                                                let _e9655_ = ((_e9640_.member_2_ * _e9622_) + (_e9640_.member_3_ * _e9628_));
                                                let _e9658_ = ((_e9640_.member_2_ * _e9625_) + (_e9640_.member_3_ * _e9631_));
                                                let _e9662_ = (((_e9640_.member * _e9635_) + (_e9640_.member_1_ * _e9639_)) + _e9640_.member_4_);
                                                let _e9666_ = (((_e9640_.member_2_ * _e9635_) + (_e9640_.member_3_ * _e9639_)) + _e9640_.member_5_);
                                                let _e9667_ = local[0];
                                                let _e9676_ = ((_e9667_.member * _e9649_) + (_e9667_.member_1_ * _e9655_));
                                                let _e9679_ = ((_e9667_.member * _e9652_) + (_e9667_.member_1_ * _e9658_));
                                                let _e9682_ = ((_e9667_.member_2_ * _e9649_) + (_e9667_.member_3_ * _e9655_));
                                                let _e9685_ = ((_e9667_.member_2_ * _e9652_) + (_e9667_.member_3_ * _e9658_));
                                                let _e9689_ = (((_e9667_.member * _e9662_) + (_e9667_.member_1_ * _e9666_)) + _e9667_.member_4_);
                                                let _e9693_ = (((_e9667_.member_2_ * _e9662_) + (_e9667_.member_3_ * _e9666_)) + _e9667_.member_5_);
                                                let _e9694_ = (_e9545_ == 0u);
                                                if _e9694_ {
                                                    let _e9711_ = (_e9558_ & 3u);
                                                    switch bitcast<i32>(_e9711_) {
                                                        case 0: {
                                                            phi_593_ = _e9483_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_593_ = _e9483_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_593_ = _e9483_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_593_ = _e9483_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9718_ = phi_593_;
                                                    switch bitcast<i32>(_e9711_) {
                                                        case 0: {
                                                            phi_604_ = _e9490_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_604_ = _e9490_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_604_ = _e9490_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_604_ = _e9490_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9725_ = phi_604_;
                                                    phi_629_ = array<f32, 2>(_e9718_, _e9725_);
                                                } else {
                                                    let _e9695_ = (_e9558_ & 3u);
                                                    switch bitcast<i32>(_e9695_) {
                                                        case 0: {
                                                            phi_616_ = _e9497_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_616_ = _e9497_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_616_ = _e9497_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_616_ = _e9497_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9702_ = phi_616_;
                                                    switch bitcast<i32>(_e9695_) {
                                                        case 0: {
                                                            phi_627_ = _e9504_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_627_ = _e9504_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_627_ = _e9504_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_627_ = _e9504_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9709_ = phi_627_;
                                                    phi_629_ = array<f32, 2>(_e9702_, _e9709_);
                                                }
                                                let _e9728_ = phi_629_;
                                                let _e9729_ = (_e111_ & 255u);
                                                let _e9731_ = (_e9729_ >> bitcast<u32>(1i));
                                                let _e9733_ = ((_e9729_ & 1u) != 0u);
                                                if _e9733_ {
                                                    let _e9734_ = (_e9731_ & 127u);
                                                    if (_e9734_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9734_] = _e9676_;
                                                    let _e9737_ = (128u + _e9734_);
                                                    if (_e9737_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9737_] = _e9679_;
                                                    let _e9740_ = (256u + _e9734_);
                                                    if (_e9740_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9740_] = _e9682_;
                                                    let _e9743_ = (384u + _e9734_);
                                                    if (_e9743_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9743_] = _e9685_;
                                                    let _e9746_ = (512u + _e9734_);
                                                    if (_e9746_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9746_] = _e9689_;
                                                    let _e9749_ = (640u + _e9734_);
                                                    if (_e9749_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9749_] = _e9693_;
                                                }
                                                workgroupBarrier();
                                                if _e9733_ {
                                                    phi_754_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    phi_755_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                } else {
                                                    let _e9752_ = (_e9731_ & 127u);
                                                    if (_e9752_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9755_ = scan_scratch[_e9752_];
                                                    let _e9756_ = (128u + _e9752_);
                                                    if (_e9756_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9759_ = scan_scratch[_e9756_];
                                                    let _e9760_ = (256u + _e9752_);
                                                    if (_e9760_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9763_ = scan_scratch[_e9760_];
                                                    let _e9764_ = (384u + _e9752_);
                                                    if (_e9764_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9767_ = scan_scratch[_e9764_];
                                                    let _e9768_ = (512u + _e9752_);
                                                    if (_e9768_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9771_ = scan_scratch[_e9768_];
                                                    let _e9772_ = (640u + _e9752_);
                                                    if (_e9772_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9775_ = scan_scratch[_e9772_];
                                                    phi_754_ = type_25_(((_e9676_ * _e9755_) + (_e9679_ * _e9763_)), ((_e9676_ * _e9759_) + (_e9679_ * _e9767_)), ((_e9682_ * _e9755_) + (_e9685_ * _e9763_)), ((_e9682_ * _e9759_) + (_e9685_ * _e9767_)), (((_e9676_ * _e9771_) + (_e9679_ * _e9775_)) + _e9689_), (((_e9682_ * _e9771_) + (_e9685_ * _e9775_)) + _e9693_));
                                                    phi_755_ = type_25_(_e9755_, _e9759_, _e9763_, _e9767_, _e9771_, _e9775_);
                                                }
                                                let _e9799_ = phi_754_;
                                                let _e9801_ = phi_755_;
                                                workgroupBarrier();
                                                if _e9733_ {
                                                } else {
                                                    let _e9802_ = (_e9731_ & 127u);
                                                    if (_e9802_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9802_] = _e9799_.member;
                                                    let _e9807_ = (128u + _e9802_);
                                                    if (_e9807_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9807_] = _e9799_.member_1_;
                                                    let _e9811_ = (256u + _e9802_);
                                                    if (_e9811_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9811_] = _e9799_.member_2_;
                                                    let _e9815_ = (384u + _e9802_);
                                                    if (_e9815_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9815_] = _e9799_.member_3_;
                                                    let _e9819_ = (512u + _e9802_);
                                                    if (_e9819_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9819_] = _e9799_.member_4_;
                                                    let _e9823_ = (640u + _e9802_);
                                                    if (_e9823_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9823_] = _e9799_.member_5_;
                                                }
                                                workgroupBarrier();
                                                let _e9826_ = (_e9729_ < 128u);
                                                if _e9826_ {
                                                    let _e9827_ = (_e9729_ & 127u);
                                                    if (_e9827_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9830_ = scan_scratch[_e9827_];
                                                    let _e9831_ = (128u + _e9827_);
                                                    if (_e9831_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9834_ = scan_scratch[_e9831_];
                                                    let _e9835_ = (256u + _e9827_);
                                                    if (_e9835_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9838_ = scan_scratch[_e9835_];
                                                    let _e9839_ = (384u + _e9827_);
                                                    if (_e9839_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9842_ = scan_scratch[_e9839_];
                                                    let _e9843_ = (512u + _e9827_);
                                                    if (_e9843_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9846_ = scan_scratch[_e9843_];
                                                    let _e9847_ = (640u + _e9827_);
                                                    if (_e9847_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9850_ = scan_scratch[_e9847_];
                                                    phi_861_ = type_25_(_e9830_, _e9834_, _e9838_, _e9842_, _e9846_, _e9850_);
                                                } else {
                                                    phi_861_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e9853_ = phi_861_;
                                                phi_863_ = 1u;
                                                phi_866_ = _e9853_;
                                                loop {
                                                    let _e9855_ = phi_863_;
                                                    let _e9857_ = phi_866_;
                                                    let _e9858_ = (_e9855_ < 128u);
                                                    if _e9858_ {
                                                        if _e9826_ {
                                                            let _e9859_ = (_e9729_ + _e9855_);
                                                            let _e9860_ = (_e9859_ < 128u);
                                                            if _e9860_ {
                                                                let _e9861_ = (_e9859_ & 127u);
                                                                if (_e9861_ < 1024u) {
                                                                } else {
                                                                    phi_20888_ = true;
                                                                    break;
                                                                }
                                                                let _e9864_ = scan_scratch[_e9861_];
                                                                let _e9865_ = (128u + _e9861_);
                                                                if (_e9865_ < 1024u) {
                                                                } else {
                                                                    phi_20888_ = true;
                                                                    break;
                                                                }
                                                                let _e9868_ = scan_scratch[_e9865_];
                                                                let _e9869_ = (256u + _e9861_);
                                                                if (_e9869_ < 1024u) {
                                                                } else {
                                                                    phi_20888_ = true;
                                                                    break;
                                                                }
                                                                let _e9872_ = scan_scratch[_e9869_];
                                                                let _e9873_ = (384u + _e9861_);
                                                                if (_e9873_ < 1024u) {
                                                                } else {
                                                                    phi_20888_ = true;
                                                                    break;
                                                                }
                                                                let _e9876_ = scan_scratch[_e9873_];
                                                                let _e9877_ = (512u + _e9861_);
                                                                if (_e9877_ < 1024u) {
                                                                } else {
                                                                    phi_20888_ = true;
                                                                    break;
                                                                }
                                                                let _e9880_ = scan_scratch[_e9877_];
                                                                let _e9881_ = (640u + _e9861_);
                                                                if (_e9881_ < 1024u) {
                                                                } else {
                                                                    phi_20888_ = true;
                                                                    break;
                                                                }
                                                                let _e9884_ = scan_scratch[_e9881_];
                                                                phi_967_ = type_25_(((_e9857_.member * _e9864_) + (_e9857_.member_1_ * _e9872_)), ((_e9857_.member * _e9868_) + (_e9857_.member_1_ * _e9876_)), ((_e9857_.member_2_ * _e9864_) + (_e9857_.member_3_ * _e9872_)), ((_e9857_.member_2_ * _e9868_) + (_e9857_.member_3_ * _e9876_)), (((_e9857_.member * _e9880_) + (_e9857_.member_1_ * _e9884_)) + _e9857_.member_4_), (((_e9857_.member_2_ * _e9880_) + (_e9857_.member_3_ * _e9884_)) + _e9857_.member_5_));
                                                            } else {
                                                                phi_967_ = type_25_();
                                                            }
                                                            let _e9913_ = phi_967_;
                                                            phi_969_ = _e9913_;
                                                            phi_970_ = select(true, false, _e9860_);
                                                        } else {
                                                            phi_969_ = type_25_();
                                                            phi_970_ = true;
                                                        }
                                                        let _e9916_ = phi_969_;
                                                        let _e9918_ = phi_970_;
                                                        if _e9918_ {
                                                            phi_974_ = _e9857_;
                                                        } else {
                                                            phi_974_ = _e9916_;
                                                        }
                                                        let _e9920_ = phi_974_;
                                                        workgroupBarrier();
                                                        if _e9826_ {
                                                            let _e9921_ = (_e9729_ & 127u);
                                                            if (_e9921_ < 1024u) {
                                                            } else {
                                                                phi_20888_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9921_] = _e9920_.member;
                                                            let _e9926_ = (128u + _e9921_);
                                                            if (_e9926_ < 1024u) {
                                                            } else {
                                                                phi_20888_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9926_] = _e9920_.member_1_;
                                                            let _e9930_ = (256u + _e9921_);
                                                            if (_e9930_ < 1024u) {
                                                            } else {
                                                                phi_20888_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9930_] = _e9920_.member_2_;
                                                            let _e9934_ = (384u + _e9921_);
                                                            if (_e9934_ < 1024u) {
                                                            } else {
                                                                phi_20888_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9934_] = _e9920_.member_3_;
                                                            let _e9938_ = (512u + _e9921_);
                                                            if (_e9938_ < 1024u) {
                                                            } else {
                                                                phi_20888_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9938_] = _e9920_.member_4_;
                                                            let _e9942_ = (640u + _e9921_);
                                                            if (_e9942_ < 1024u) {
                                                            } else {
                                                                phi_20888_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9942_] = _e9920_.member_5_;
                                                            phi_1027_ = _e9920_;
                                                        } else {
                                                            phi_1027_ = _e9857_;
                                                        }
                                                        let _e9946_ = phi_1027_;
                                                        workgroupBarrier();
                                                        phi_864_ = (_e9855_ << bitcast<u32>(1i));
                                                        phi_867_ = _e9946_;
                                                    } else {
                                                        phi_864_ = u32();
                                                        phi_867_ = type_25_();
                                                    }
                                                    let _e9950_ = phi_864_;
                                                    let _e9952_ = phi_867_;
                                                    phi_863_ = _e9950_;
                                                    phi_866_ = _e9952_;
                                                    phi_20888_ = _e9605_;
                                                    if !(_e9858_) {
                                                        break;
                                                    }
                                                }
                                                let _e9955_ = phi_20888_;
                                                phi_20915_ = _e9955_;
                                                if _e9955_ {
                                                    break;
                                                }
                                                let _e9956_ = (_e9731_ + 1u);
                                                if (_e9956_ < 128u) {
                                                    let _e9958_ = (_e9956_ & 127u);
                                                    if (_e9958_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9961_ = scan_scratch[_e9958_];
                                                    let _e9962_ = (128u + _e9958_);
                                                    if (_e9962_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9965_ = scan_scratch[_e9962_];
                                                    let _e9966_ = (256u + _e9958_);
                                                    if (_e9966_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9969_ = scan_scratch[_e9966_];
                                                    let _e9970_ = (384u + _e9958_);
                                                    if (_e9970_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9973_ = scan_scratch[_e9970_];
                                                    let _e9974_ = (512u + _e9958_);
                                                    if (_e9974_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9977_ = scan_scratch[_e9974_];
                                                    let _e9978_ = (640u + _e9958_);
                                                    if (_e9978_ < 1024u) {
                                                    } else {
                                                        phi_20915_ = true;
                                                        break;
                                                    }
                                                    let _e9981_ = scan_scratch[_e9978_];
                                                    phi_1085_ = type_25_(_e9961_, _e9965_, _e9969_, _e9973_, _e9977_, _e9981_);
                                                } else {
                                                    phi_1085_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e9984_ = phi_1085_;
                                                if _e9733_ {
                                                    phi_1136_ = _e9984_;
                                                } else {
                                                    phi_1136_ = type_25_(((_e9801_.member * _e9984_.member) + (_e9801_.member_1_ * _e9984_.member_2_)), ((_e9801_.member * _e9984_.member_1_) + (_e9801_.member_1_ * _e9984_.member_3_)), ((_e9801_.member_2_ * _e9984_.member) + (_e9801_.member_3_ * _e9984_.member_2_)), ((_e9801_.member_2_ * _e9984_.member_1_) + (_e9801_.member_3_ * _e9984_.member_3_)), (((_e9801_.member * _e9984_.member_4_) + (_e9801_.member_1_ * _e9984_.member_5_)) + _e9801_.member_4_), (((_e9801_.member_2_ * _e9984_.member_4_) + (_e9801_.member_3_ * _e9984_.member_5_)) + _e9801_.member_5_));
                                                }
                                                let _e10019_ = phi_1136_;
                                                let _e10021_ = scan_scratch[0];
                                                let _e10023_ = scan_scratch[128];
                                                let _e10025_ = scan_scratch[256];
                                                let _e10027_ = scan_scratch[384];
                                                let _e10029_ = scan_scratch[512];
                                                let _e10031_ = scan_scratch[640];
                                                workgroupBarrier();
                                                let _e10040_ = (((_e10019_.member * _e9728_[0]) + (_e10019_.member_1_ * _e9728_[1])) + _e10019_.member_4_);
                                                let _e10047_ = (((_e10019_.member_2_ * _e9728_[0]) + (_e10019_.member_3_ * _e9728_[1])) + _e10019_.member_5_);
                                                let _e10048_ = local[3];
                                                let _e10058_ = (((_e10048_.member * _e10040_) + (_e10048_.member_1_ * _e10047_)) + _e10048_.member_4_);
                                                let _e10062_ = (((_e10048_.member_2_ * _e10040_) + (_e10048_.member_3_ * _e10047_)) + _e10048_.member_5_);
                                                let _e10063_ = local[2];
                                                let _e10073_ = (((_e10063_.member * _e10058_) + (_e10063_.member_1_ * _e10062_)) + _e10063_.member_4_);
                                                let _e10077_ = (((_e10063_.member_2_ * _e10058_) + (_e10063_.member_3_ * _e10062_)) + _e10063_.member_5_);
                                                let _e10078_ = local[1];
                                                local_1_[0] = array<f32, 2>((((_e10078_.member * _e10073_) + (_e10078_.member_1_ * _e10077_)) + _e10078_.member_4_), (((_e10078_.member_2_ * _e10073_) + (_e10078_.member_3_ * _e10077_)) + _e10078_.member_5_));
                                                local_1_[1] = array<f32, 2>(_e10073_, _e10077_);
                                                local_1_[2] = array<f32, 2>(_e10058_, _e10062_);
                                                local_1_[3] = array<f32, 2>(_e10040_, _e10047_);
                                                workgroupBarrier();
                                                phi_1293_ = 0u;
                                                loop {
                                                    let _e10102_ = phi_1293_;
                                                    let _e10103_ = (_e10102_ < 4u);
                                                    if _e10103_ {
                                                        let _e10105_ = ((_e111_ * 4u) + _e10102_);
                                                        if (_e10105_ < _e125_) {
                                                            let _e10116_ = ((((_e132_ * 8u) + (((_e131_ * _e125_) + _e10105_) * 16u)) + (((_e9545_ * 4u) + _e9558_) * 2u)) + 1u);
                                                            if _e10103_ {
                                                            } else {
                                                                phi_20904_ = true;
                                                                break;
                                                            }
                                                            let _e10119_ = local[_e10102_].member_4_;
                                                            if _e10103_ {
                                                            } else {
                                                                phi_20904_ = true;
                                                                break;
                                                            }
                                                            let _e10122_ = local[_e10102_].member_5_;
                                                            if _e10103_ {
                                                            } else {
                                                                phi_20904_ = true;
                                                                break;
                                                            }
                                                            let _e10125_ = local_1_[_e10102_][0];
                                                            let _e10126_ = bitcast<u32>(_e10125_);
                                                            let _e10127_ = (_e10126_ & 2139095040u);
                                                            if (_e10127_ == 2139095040u) {
                                                                phi_1352_ = true;
                                                            } else {
                                                                phi_1352_ = (_e10127_ == 0u);
                                                            }
                                                            let _e10131_ = phi_1352_;
                                                            if _e10103_ {
                                                            } else {
                                                                phi_20904_ = true;
                                                                break;
                                                            }
                                                            let _e10136_ = local_1_[_e10102_][1];
                                                            let _e10137_ = bitcast<u32>(_e10136_);
                                                            let _e10138_ = (_e10137_ & 2139095040u);
                                                            if (_e10138_ == 2139095040u) {
                                                                phi_1376_ = true;
                                                            } else {
                                                                phi_1376_ = (_e10138_ == 0u);
                                                            }
                                                            let _e10142_ = phi_1376_;
                                                            let _e10146_ = (_e10116_ < _e109_);
                                                            if _e10146_ {
                                                                if _e10146_ {
                                                                } else {
                                                                    phi_20904_ = true;
                                                                    break;
                                                                }
                                                                tile_adj_boundaries.member[_e10116_] = vec4<f32>(_e10119_, _e10122_, bitcast<f32>(select(_e10126_, 0u, _e10131_)), bitcast<f32>(select(_e10137_, 0u, _e10142_)));
                                                            }
                                                        }
                                                        phi_1294_ = (_e10102_ + 1u);
                                                    } else {
                                                        phi_1294_ = u32();
                                                    }
                                                    let _e10151_ = phi_1294_;
                                                    phi_1293_ = _e10151_;
                                                    phi_20904_ = _e9955_;
                                                    if !(_e10103_) {
                                                        break;
                                                    }
                                                }
                                                let _e10154_ = phi_20904_;
                                                phi_20915_ = _e10154_;
                                                if _e10154_ {
                                                    break;
                                                }
                                                if (_e111_ == 0u) {
                                                    let _e10159_ = (((_e10021_ * _e9728_[0]) + (_e10023_ * _e9728_[1])) + _e10029_);
                                                    let _e10163_ = (((_e10025_ * _e9728_[0]) + (_e10027_ * _e9728_[1])) + _e10031_);
                                                    if _e9694_ {
                                                        let _e10227_ = bitcast<u32>(_e10159_);
                                                        let _e10228_ = (_e10227_ & 2139095040u);
                                                        if (_e10228_ == 2139095040u) {
                                                            phi_1424_ = true;
                                                        } else {
                                                            phi_1424_ = (_e10228_ == 0u);
                                                        }
                                                        let _e10232_ = phi_1424_;
                                                        let _e10234_ = bitcast<f32>(select(_e10227_, 0u, _e10232_));
                                                        let _e10235_ = (_e9558_ & 3u);
                                                        switch bitcast<i32>(_e10235_) {
                                                            case 0: {
                                                                phi_1440_ = vec4<f32>(_e10234_, _e9556_.y, _e9556_.z, _e9556_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1440_ = vec4<f32>(_e9556_.x, _e10234_, _e9556_.z, _e9556_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1440_ = vec4<f32>(_e9556_.x, _e9556_.y, _e10234_, _e9556_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1440_ = vec4<f32>(_e9556_.x, _e9556_.y, _e9556_.z, _e10234_);
                                                                break;
                                                            }
                                                        }
                                                        let _e10258_ = phi_1440_;
                                                        let _e10259_ = bitcast<u32>(_e10163_);
                                                        let _e10260_ = (_e10259_ & 2139095040u);
                                                        if (_e10260_ == 2139095040u) {
                                                            phi_1451_ = true;
                                                        } else {
                                                            phi_1451_ = (_e10260_ == 0u);
                                                        }
                                                        let _e10264_ = phi_1451_;
                                                        let _e10266_ = bitcast<f32>(select(_e10259_, 0u, _e10264_));
                                                        switch bitcast<i32>(_e10235_) {
                                                            case 0: {
                                                                phi_1467_ = vec4<f32>(_e10266_, _e9554_.y, _e9554_.z, _e9554_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1467_ = vec4<f32>(_e9554_.x, _e10266_, _e9554_.z, _e9554_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1467_ = vec4<f32>(_e9554_.x, _e9554_.y, _e10266_, _e9554_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1467_ = vec4<f32>(_e9554_.x, _e9554_.y, _e9554_.z, _e10266_);
                                                                break;
                                                            }
                                                        }
                                                        let _e10289_ = phi_1467_;
                                                        phi_1522_ = _e9550_;
                                                        phi_1523_ = _e9552_;
                                                        phi_1524_ = _e10289_;
                                                        phi_1525_ = _e10258_;
                                                    } else {
                                                        let _e10164_ = bitcast<u32>(_e10159_);
                                                        let _e10165_ = (_e10164_ & 2139095040u);
                                                        if (_e10165_ == 2139095040u) {
                                                            phi_1478_ = true;
                                                        } else {
                                                            phi_1478_ = (_e10165_ == 0u);
                                                        }
                                                        let _e10169_ = phi_1478_;
                                                        let _e10171_ = bitcast<f32>(select(_e10164_, 0u, _e10169_));
                                                        let _e10172_ = (_e9558_ & 3u);
                                                        switch bitcast<i32>(_e10172_) {
                                                            case 0: {
                                                                phi_1494_ = vec4<f32>(_e10171_, _e9552_.y, _e9552_.z, _e9552_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1494_ = vec4<f32>(_e9552_.x, _e10171_, _e9552_.z, _e9552_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1494_ = vec4<f32>(_e9552_.x, _e9552_.y, _e10171_, _e9552_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1494_ = vec4<f32>(_e9552_.x, _e9552_.y, _e9552_.z, _e10171_);
                                                                break;
                                                            }
                                                        }
                                                        let _e10195_ = phi_1494_;
                                                        let _e10196_ = bitcast<u32>(_e10163_);
                                                        let _e10197_ = (_e10196_ & 2139095040u);
                                                        if (_e10197_ == 2139095040u) {
                                                            phi_1505_ = true;
                                                        } else {
                                                            phi_1505_ = (_e10197_ == 0u);
                                                        }
                                                        let _e10201_ = phi_1505_;
                                                        let _e10203_ = bitcast<f32>(select(_e10196_, 0u, _e10201_));
                                                        switch bitcast<i32>(_e10172_) {
                                                            case 0: {
                                                                phi_1521_ = vec4<f32>(_e10203_, _e9550_.y, _e9550_.z, _e9550_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1521_ = vec4<f32>(_e9550_.x, _e10203_, _e9550_.z, _e9550_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1521_ = vec4<f32>(_e9550_.x, _e9550_.y, _e10203_, _e9550_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1521_ = vec4<f32>(_e9550_.x, _e9550_.y, _e9550_.z, _e10203_);
                                                                break;
                                                            }
                                                        }
                                                        let _e10226_ = phi_1521_;
                                                        phi_1522_ = _e10226_;
                                                        phi_1523_ = _e10195_;
                                                        phi_1524_ = _e9554_;
                                                        phi_1525_ = _e9556_;
                                                    }
                                                    let _e10291_ = phi_1522_;
                                                    let _e10293_ = phi_1523_;
                                                    let _e10295_ = phi_1524_;
                                                    let _e10297_ = phi_1525_;
                                                    phi_1526_ = _e10291_;
                                                    phi_1527_ = _e10293_;
                                                    phi_1528_ = _e10295_;
                                                    phi_1529_ = _e10297_;
                                                } else {
                                                    phi_1526_ = _e9550_;
                                                    phi_1527_ = _e9552_;
                                                    phi_1528_ = _e9554_;
                                                    phi_1529_ = _e9556_;
                                                }
                                                let _e10299_ = phi_1526_;
                                                let _e10301_ = phi_1527_;
                                                let _e10303_ = phi_1528_;
                                                let _e10305_ = phi_1529_;
                                                phi_20916_ = _e10154_;
                                                phi_309_ = _e10299_;
                                                phi_312_ = _e10301_;
                                                phi_314_ = _e10303_;
                                                phi_316_ = _e10305_;
                                                phi_318_ = (_e9558_ + 1u);
                                            } else {
                                                phi_20916_ = _e9548_;
                                                phi_309_ = vec4<f32>();
                                                phi_312_ = vec4<f32>();
                                                phi_314_ = vec4<f32>();
                                                phi_316_ = vec4<f32>();
                                                phi_318_ = u32();
                                            }
                                            let _e10308_ = phi_20916_;
                                            let _e10310_ = phi_309_;
                                            let _e10312_ = phi_312_;
                                            let _e10314_ = phi_314_;
                                            let _e10316_ = phi_316_;
                                            let _e10318_ = phi_318_;
                                            phi_20877_ = _e10308_;
                                            phi_308_ = _e10310_;
                                            phi_311_ = _e10312_;
                                            phi_313_ = _e10314_;
                                            phi_315_ = _e10316_;
                                            phi_317_ = _e10318_;
                                            phi_20915_ = _e10308_;
                                            if !(_e9559_) {
                                                break;
                                            }
                                        }
                                        let _e10321_ = phi_20915_;
                                        phi_20931_ = _e10321_;
                                        if _e10321_ {
                                            break;
                                        }
                                        phi_20932_ = _e10321_;
                                        let _e11560_ = local_113_;
                                        phi_291_ = _e11560_;
                                        let _e11563_ = local_114_;
                                        phi_294_ = _e11563_;
                                        let _e11566_ = local_115_;
                                        phi_296_ = _e11566_;
                                        let _e11569_ = local_116_;
                                        phi_298_ = _e11569_;
                                        phi_300_ = (_e9545_ + 1u);
                                    } else {
                                        phi_20932_ = _e9535_;
                                        phi_291_ = vec4<f32>();
                                        phi_294_ = vec4<f32>();
                                        phi_296_ = vec4<f32>();
                                        phi_298_ = vec4<f32>();
                                        phi_300_ = u32();
                                    }
                                    let _e10324_ = phi_20932_;
                                    let _e10326_ = phi_291_;
                                    let _e10328_ = phi_294_;
                                    let _e10330_ = phi_296_;
                                    let _e10332_ = phi_298_;
                                    let _e10334_ = phi_300_;
                                    phi_20878_ = _e10324_;
                                    phi_290_ = _e10326_;
                                    phi_293_ = _e10328_;
                                    phi_295_ = _e10330_;
                                    phi_297_ = _e10332_;
                                    phi_299_ = _e10334_;
                                    phi_20931_ = _e10324_;
                                    if !(_e9546_) {
                                        break;
                                    }
                                }
                                let _e10337_ = phi_20931_;
                                if _e10337_ {
                                    break;
                                }
                                if (_e111_ == 0u) {
                                    if _e9506_ {
                                        if _e9506_ {
                                        } else {
                                            break;
                                        }
                                        let _e10342_ = local_109_;
                                        tile_adj_boundaries.member[_e9505_] = _e10342_;
                                    }
                                    if _e9513_ {
                                        if _e9513_ {
                                        } else {
                                            break;
                                        }
                                        let _e10346_ = local_110_;
                                        tile_adj_boundaries.member[_e9512_] = _e10346_;
                                    }
                                    if _e137_ {
                                    } else {
                                        if _e9520_ {
                                            if _e9520_ {
                                            } else {
                                                break;
                                            }
                                            let _e10350_ = local_111_;
                                            tile_adj_boundaries.member[_e9519_] = _e10350_;
                                        }
                                        if _e9527_ {
                                            if _e9527_ {
                                            } else {
                                                break;
                                            }
                                            let _e10354_ = local_112_;
                                            tile_adj_boundaries.member[_e9526_] = _e10354_;
                                        }
                                    }
                                }
                            } else {
                                let _e144_ = uniforms.member.member_4_;
                                let _e146_ = (_e144_ + _e91_.x);
                                if (_e146_ >= _e125_) {
                                } else {
                                    let _e148_ = (_e131_ * 20u);
                                    let _e149_ = (_e148_ < _e99_);
                                    if _e149_ {
                                        if _e149_ {
                                        } else {
                                            break;
                                        }
                                        let _e152_ = stage_params.member[_e148_];
                                        phi_1604_ = _e152_;
                                    } else {
                                        phi_1604_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e154_ = phi_1604_;
                                    let _e155_ = (_e148_ + 1u);
                                    let _e156_ = (_e155_ < _e99_);
                                    if _e156_ {
                                        if _e156_ {
                                        } else {
                                            break;
                                        }
                                        let _e159_ = stage_params.member[_e155_];
                                        phi_1617_ = _e159_;
                                    } else {
                                        phi_1617_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e161_ = phi_1617_;
                                    let _e162_ = (_e148_ + 2u);
                                    let _e163_ = (_e162_ < _e99_);
                                    if _e163_ {
                                        if _e163_ {
                                        } else {
                                            break;
                                        }
                                        let _e166_ = stage_params.member[_e162_];
                                        phi_1630_ = _e166_;
                                    } else {
                                        phi_1630_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e168_ = phi_1630_;
                                    let _e169_ = (_e148_ + 3u);
                                    let _e170_ = (_e169_ < _e99_);
                                    if _e170_ {
                                        if _e170_ {
                                        } else {
                                            break;
                                        }
                                        let _e173_ = stage_params.member[_e169_];
                                        phi_1643_ = _e173_;
                                    } else {
                                        phi_1643_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e175_ = phi_1643_;
                                    let _e176_ = (_e148_ + 4u);
                                    let _e177_ = (_e176_ < _e99_);
                                    if _e177_ {
                                        if _e177_ {
                                        } else {
                                            break;
                                        }
                                        let _e180_ = stage_params.member[_e176_];
                                        phi_1656_ = _e180_;
                                    } else {
                                        phi_1656_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e182_ = phi_1656_;
                                    let _e183_ = (_e148_ + 5u);
                                    let _e184_ = (_e183_ < _e99_);
                                    if _e184_ {
                                        if _e184_ {
                                        } else {
                                            break;
                                        }
                                        let _e187_ = stage_params.member[_e183_];
                                        phi_1669_ = _e187_;
                                    } else {
                                        phi_1669_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e189_ = phi_1669_;
                                    let _e190_ = (_e148_ + 6u);
                                    let _e191_ = (_e190_ < _e99_);
                                    if _e191_ {
                                        if _e191_ {
                                        } else {
                                            break;
                                        }
                                        let _e194_ = stage_params.member[_e190_];
                                        phi_1682_ = _e194_;
                                    } else {
                                        phi_1682_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e196_ = phi_1682_;
                                    let _e197_ = (_e148_ + 7u);
                                    let _e198_ = (_e197_ < _e99_);
                                    if _e198_ {
                                        if _e198_ {
                                        } else {
                                            break;
                                        }
                                        let _e201_ = stage_params.member[_e197_];
                                        phi_1695_ = _e201_;
                                    } else {
                                        phi_1695_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e203_ = phi_1695_;
                                    let _e204_ = (_e148_ + 8u);
                                    let _e205_ = (_e204_ < _e99_);
                                    if _e205_ {
                                        if _e205_ {
                                        } else {
                                            break;
                                        }
                                        let _e208_ = stage_params.member[_e204_];
                                        phi_1708_ = _e208_;
                                    } else {
                                        phi_1708_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e210_ = phi_1708_;
                                    let _e211_ = (_e148_ + 9u);
                                    let _e212_ = (_e211_ < _e99_);
                                    if _e212_ {
                                        if _e212_ {
                                        } else {
                                            break;
                                        }
                                        let _e215_ = stage_params.member[_e211_];
                                        phi_1721_ = _e215_;
                                    } else {
                                        phi_1721_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e217_ = phi_1721_;
                                    let _e218_ = (_e148_ + 10u);
                                    let _e219_ = (_e218_ < _e99_);
                                    if _e219_ {
                                        if _e219_ {
                                        } else {
                                            break;
                                        }
                                        let _e222_ = stage_params.member[_e218_];
                                        phi_1734_ = _e222_;
                                    } else {
                                        phi_1734_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e224_ = phi_1734_;
                                    let _e225_ = (_e148_ + 11u);
                                    let _e226_ = (_e225_ < _e99_);
                                    if _e226_ {
                                        if _e226_ {
                                        } else {
                                            break;
                                        }
                                        let _e229_ = stage_params.member[_e225_];
                                        phi_1747_ = _e229_;
                                    } else {
                                        phi_1747_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e231_ = phi_1747_;
                                    let _e232_ = (_e148_ + 12u);
                                    let _e233_ = (_e232_ < _e99_);
                                    if _e233_ {
                                        if _e233_ {
                                        } else {
                                            break;
                                        }
                                        let _e236_ = stage_params.member[_e232_];
                                        phi_1760_ = _e236_;
                                    } else {
                                        phi_1760_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e238_ = phi_1760_;
                                    let _e240_ = (_e148_ + 13u);
                                    let _e241_ = (_e240_ < _e99_);
                                    if _e241_ {
                                        if _e241_ {
                                        } else {
                                            break;
                                        }
                                        let _e244_ = stage_params.member[_e240_];
                                        phi_1774_ = _e244_;
                                    } else {
                                        phi_1774_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e246_ = phi_1774_;
                                    let _e247_ = (_e148_ + 14u);
                                    let _e248_ = (_e247_ < _e99_);
                                    if _e248_ {
                                        if _e248_ {
                                        } else {
                                            break;
                                        }
                                        let _e251_ = stage_params.member[_e247_];
                                        phi_1787_ = _e251_;
                                    } else {
                                        phi_1787_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e253_ = phi_1787_;
                                    let _e254_ = (_e148_ + 15u);
                                    let _e255_ = (_e254_ < _e99_);
                                    if _e255_ {
                                        if _e255_ {
                                        } else {
                                            break;
                                        }
                                        let _e258_ = stage_params.member[_e254_];
                                        phi_1800_ = _e258_;
                                    } else {
                                        phi_1800_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e260_ = phi_1800_;
                                    let _e261_ = (_e148_ + 16u);
                                    let _e262_ = (_e261_ < _e99_);
                                    if _e262_ {
                                        if _e262_ {
                                        } else {
                                            break;
                                        }
                                        let _e265_ = stage_params.member[_e261_];
                                        phi_1813_ = _e265_;
                                    } else {
                                        phi_1813_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e267_ = phi_1813_;
                                    let _e268_ = (_e148_ + 17u);
                                    let _e269_ = (_e268_ < _e99_);
                                    if _e269_ {
                                        if _e269_ {
                                        } else {
                                            break;
                                        }
                                        let _e272_ = stage_params.member[_e268_];
                                        phi_1826_ = _e272_;
                                    } else {
                                        phi_1826_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e274_ = phi_1826_;
                                    let _e275_ = (_e148_ + 18u);
                                    let _e276_ = (_e275_ < _e99_);
                                    if _e276_ {
                                        if _e276_ {
                                        } else {
                                            break;
                                        }
                                        let _e279_ = stage_params.member[_e275_];
                                        phi_1839_ = _e279_;
                                    } else {
                                        phi_1839_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e281_ = phi_1839_;
                                    let _e285_ = ((_e135_ & 4u) != 0u);
                                    let _e288_ = uniforms.member.member_6_;
                                    let _e289_ = select(2u, 1u, _e137_);
                                    let _e290_ = select(4u, 2u, _e137_);
                                    let _e292_ = (_e146_ * 256u);
                                    let _e293_ = (_e292_ + _e111_);
                                    let _e294_ = (_e293_ < _e122_);
                                    if (_e292_ >= _e122_) {
                                        phi_1889_ = 0u;
                                    } else {
                                        let _e296_ = (_e122_ - _e292_);
                                        phi_1889_ = select(_e296_, 256u, (_e296_ > 256u));
                                    }
                                    let _e300_ = phi_1889_;
                                    let _e302_ = ((_e131_ * _e122_) + _e293_);
                                    let _e303_ = (_e132_ * _e122_);
                                    if _e294_ {
                                        if (_e288_ == 0u) {
                                            let _e397_ = (((_e91_.z * _e122_) + _e293_) * _e289_);
                                            let _e398_ = (_e397_ < _e95_);
                                            if _e398_ {
                                                if _e398_ {
                                                } else {
                                                    break;
                                                }
                                                let _e401_ = inputs.member[_e397_];
                                                phi_1914_ = _e401_;
                                            } else {
                                                phi_1914_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e403_ = phi_1914_;
                                            if _e137_ {
                                                phi_1931_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e404_ = (_e397_ + 1u);
                                                let _e405_ = (_e404_ < _e95_);
                                                if _e405_ {
                                                    if _e405_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e408_ = inputs.member[_e404_];
                                                    phi_1930_ = _e408_;
                                                } else {
                                                    phi_1930_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e410_ = phi_1930_;
                                                phi_1931_ = _e410_;
                                            }
                                            let _e412_ = phi_1931_;
                                            if _e137_ {
                                                let _e619_ = bitcast<u32>(_e403_.x);
                                                let _e620_ = (_e619_ & 2139095040u);
                                                if (_e620_ == 2139095040u) {
                                                    phi_1946_ = true;
                                                } else {
                                                    phi_1946_ = (_e620_ == 0u);
                                                }
                                                let _e624_ = phi_1946_;
                                                let _e626_ = bitcast<f32>(select(_e619_, 0u, _e624_));
                                                let _e628_ = bitcast<u32>(_e403_.y);
                                                let _e629_ = (_e628_ & 2139095040u);
                                                if (_e629_ == 2139095040u) {
                                                    phi_1963_ = true;
                                                } else {
                                                    phi_1963_ = (_e629_ == 0u);
                                                }
                                                let _e633_ = phi_1963_;
                                                let _e635_ = bitcast<f32>(select(_e628_, 0u, _e633_));
                                                let _e637_ = bitcast<u32>(_e403_.z);
                                                let _e638_ = (_e637_ & 2139095040u);
                                                if (_e638_ == 2139095040u) {
                                                    phi_1980_ = true;
                                                } else {
                                                    phi_1980_ = (_e638_ == 0u);
                                                }
                                                let _e642_ = phi_1980_;
                                                let _e644_ = bitcast<f32>(select(_e637_, 0u, _e642_));
                                                let _e677_ = bitcast<u32>((((_e246_.x * _e626_) + (_e260_.x * _e635_)) + (_e274_.x * _e644_)));
                                                let _e678_ = (_e677_ & 2139095040u);
                                                if (_e678_ == 2139095040u) {
                                                    phi_2028_ = true;
                                                } else {
                                                    phi_2028_ = (_e678_ == 0u);
                                                }
                                                let _e682_ = phi_2028_;
                                                let _e685_ = bitcast<u32>((((_e246_.y * _e626_) + (_e260_.y * _e635_)) + (_e274_.y * _e644_)));
                                                let _e686_ = (_e685_ & 2139095040u);
                                                if (_e686_ == 2139095040u) {
                                                    phi_2044_ = true;
                                                } else {
                                                    phi_2044_ = (_e686_ == 0u);
                                                }
                                                let _e690_ = phi_2044_;
                                                let _e693_ = bitcast<u32>((((_e246_.z * _e626_) + (_e260_.z * _e635_)) + (_e274_.z * _e644_)));
                                                let _e694_ = (_e693_ & 2139095040u);
                                                if (_e694_ == 2139095040u) {
                                                    phi_2060_ = true;
                                                } else {
                                                    phi_2060_ = (_e694_ == 0u);
                                                }
                                                let _e698_ = phi_2060_;
                                                let _e701_ = bitcast<u32>((((_e246_.w * _e626_) + (_e260_.w * _e635_)) + (_e274_.w * _e644_)));
                                                let _e702_ = (_e701_ & 2139095040u);
                                                if (_e702_ == 2139095040u) {
                                                    phi_2076_ = true;
                                                } else {
                                                    phi_2076_ = (_e702_ == 0u);
                                                }
                                                let _e706_ = phi_2076_;
                                                let _e709_ = vec4<f32>(bitcast<f32>(select(_e677_, 0u, _e682_)), bitcast<f32>(select(_e685_, 0u, _e690_)), bitcast<f32>(select(_e693_, 0u, _e698_)), bitcast<f32>(select(_e701_, 0u, _e706_)));
                                                phi_2401_ = type_29_(_e709_, _e709_);
                                            } else {
                                                let _e414_ = bitcast<u32>(_e403_.x);
                                                let _e415_ = (_e414_ & 2139095040u);
                                                if (_e415_ == 2139095040u) {
                                                    phi_2095_ = true;
                                                } else {
                                                    phi_2095_ = (_e415_ == 0u);
                                                }
                                                let _e419_ = phi_2095_;
                                                let _e421_ = bitcast<f32>(select(_e414_, 0u, _e419_));
                                                let _e423_ = bitcast<u32>(_e403_.y);
                                                let _e424_ = (_e423_ & 2139095040u);
                                                if (_e424_ == 2139095040u) {
                                                    phi_2112_ = true;
                                                } else {
                                                    phi_2112_ = (_e424_ == 0u);
                                                }
                                                let _e428_ = phi_2112_;
                                                let _e430_ = bitcast<f32>(select(_e423_, 0u, _e428_));
                                                let _e432_ = bitcast<u32>(_e403_.z);
                                                let _e433_ = (_e432_ & 2139095040u);
                                                if (_e433_ == 2139095040u) {
                                                    phi_2129_ = true;
                                                } else {
                                                    phi_2129_ = (_e433_ == 0u);
                                                }
                                                let _e437_ = phi_2129_;
                                                let _e439_ = bitcast<f32>(select(_e432_, 0u, _e437_));
                                                let _e441_ = bitcast<u32>(_e403_.w);
                                                let _e442_ = (_e441_ & 2139095040u);
                                                if (_e442_ == 2139095040u) {
                                                    phi_2146_ = true;
                                                } else {
                                                    phi_2146_ = (_e442_ == 0u);
                                                }
                                                let _e446_ = phi_2146_;
                                                let _e448_ = bitcast<f32>(select(_e441_, 0u, _e446_));
                                                let _e450_ = bitcast<u32>(_e412_.x);
                                                let _e451_ = (_e450_ & 2139095040u);
                                                if (_e451_ == 2139095040u) {
                                                    phi_2163_ = true;
                                                } else {
                                                    phi_2163_ = (_e451_ == 0u);
                                                }
                                                let _e455_ = phi_2163_;
                                                let _e457_ = bitcast<f32>(select(_e450_, 0u, _e455_));
                                                let _e459_ = bitcast<u32>(_e412_.y);
                                                let _e460_ = (_e459_ & 2139095040u);
                                                if (_e460_ == 2139095040u) {
                                                    phi_2180_ = true;
                                                } else {
                                                    phi_2180_ = (_e460_ == 0u);
                                                }
                                                let _e464_ = phi_2180_;
                                                let _e466_ = bitcast<f32>(select(_e459_, 0u, _e464_));
                                                let _e468_ = (0.5f * (_e421_ + _e430_));
                                                let _e470_ = (0.5f * (_e421_ - _e430_));
                                                let _e472_ = (0.5f * (_e439_ + _e448_));
                                                let _e474_ = (0.5f * (_e439_ - _e448_));
                                                let _e476_ = (0.5f * (_e457_ + _e466_));
                                                let _e478_ = (0.5f * (_e457_ - _e466_));
                                                let _e507_ = (((_e246_.x * _e468_) + (_e260_.x * _e472_)) + (_e274_.x * _e476_));
                                                let _e508_ = (((_e246_.y * _e468_) + (_e260_.y * _e472_)) + (_e274_.y * _e476_));
                                                let _e509_ = (((_e246_.z * _e468_) + (_e260_.z * _e472_)) + (_e274_.z * _e476_));
                                                let _e510_ = (((_e246_.w * _e468_) + (_e260_.w * _e472_)) + (_e274_.w * _e476_));
                                                let _e539_ = (((_e253_.x * _e470_) + (_e267_.x * _e474_)) + (_e281_.x * _e478_));
                                                let _e540_ = (((_e253_.y * _e470_) + (_e267_.y * _e474_)) + (_e281_.y * _e478_));
                                                let _e541_ = (((_e253_.z * _e470_) + (_e267_.z * _e474_)) + (_e281_.z * _e478_));
                                                let _e542_ = (((_e253_.w * _e470_) + (_e267_.w * _e474_)) + (_e281_.w * _e478_));
                                                let _e547_ = bitcast<u32>((_e507_ + _e539_));
                                                let _e548_ = (_e547_ & 2139095040u);
                                                if (_e548_ == 2139095040u) {
                                                    phi_2276_ = true;
                                                } else {
                                                    phi_2276_ = (_e548_ == 0u);
                                                }
                                                let _e552_ = phi_2276_;
                                                let _e555_ = bitcast<u32>((_e508_ + _e540_));
                                                let _e556_ = (_e555_ & 2139095040u);
                                                if (_e556_ == 2139095040u) {
                                                    phi_2292_ = true;
                                                } else {
                                                    phi_2292_ = (_e556_ == 0u);
                                                }
                                                let _e560_ = phi_2292_;
                                                let _e563_ = bitcast<u32>((_e509_ + _e541_));
                                                let _e564_ = (_e563_ & 2139095040u);
                                                if (_e564_ == 2139095040u) {
                                                    phi_2308_ = true;
                                                } else {
                                                    phi_2308_ = (_e564_ == 0u);
                                                }
                                                let _e568_ = phi_2308_;
                                                let _e571_ = bitcast<u32>((_e510_ + _e542_));
                                                let _e572_ = (_e571_ & 2139095040u);
                                                if (_e572_ == 2139095040u) {
                                                    phi_2324_ = true;
                                                } else {
                                                    phi_2324_ = (_e572_ == 0u);
                                                }
                                                let _e576_ = phi_2324_;
                                                let _e584_ = bitcast<u32>((_e507_ - _e539_));
                                                let _e585_ = (_e584_ & 2139095040u);
                                                if (_e585_ == 2139095040u) {
                                                    phi_2345_ = true;
                                                } else {
                                                    phi_2345_ = (_e585_ == 0u);
                                                }
                                                let _e589_ = phi_2345_;
                                                let _e592_ = bitcast<u32>((_e508_ - _e540_));
                                                let _e593_ = (_e592_ & 2139095040u);
                                                if (_e593_ == 2139095040u) {
                                                    phi_2361_ = true;
                                                } else {
                                                    phi_2361_ = (_e593_ == 0u);
                                                }
                                                let _e597_ = phi_2361_;
                                                let _e600_ = bitcast<u32>((_e509_ - _e541_));
                                                let _e601_ = (_e600_ & 2139095040u);
                                                if (_e601_ == 2139095040u) {
                                                    phi_2377_ = true;
                                                } else {
                                                    phi_2377_ = (_e601_ == 0u);
                                                }
                                                let _e605_ = phi_2377_;
                                                let _e608_ = bitcast<u32>((_e510_ - _e542_));
                                                let _e609_ = (_e608_ & 2139095040u);
                                                if (_e609_ == 2139095040u) {
                                                    phi_2393_ = true;
                                                } else {
                                                    phi_2393_ = (_e609_ == 0u);
                                                }
                                                let _e613_ = phi_2393_;
                                                phi_2401_ = type_29_(vec4<f32>(bitcast<f32>(select(_e547_, 0u, _e552_)), bitcast<f32>(select(_e555_, 0u, _e560_)), bitcast<f32>(select(_e563_, 0u, _e568_)), bitcast<f32>(select(_e571_, 0u, _e576_))), vec4<f32>(bitcast<f32>(select(_e584_, 0u, _e589_)), bitcast<f32>(select(_e592_, 0u, _e597_)), bitcast<f32>(select(_e600_, 0u, _e605_)), bitcast<f32>(select(_e608_, 0u, _e613_))));
                                            }
                                            let _e712_ = phi_2401_;
                                            phi_2572_ = _e712_.member_1_;
                                            phi_2573_ = _e712_.member;
                                            phi_2574_ = _e412_;
                                            phi_2575_ = _e403_;
                                        } else {
                                            let _e305_ = (_e302_ * _e289_);
                                            let _e306_ = (_e305_ < _e95_);
                                            if _e306_ {
                                                if _e306_ {
                                                } else {
                                                    break;
                                                }
                                                let _e309_ = inputs.member[_e305_];
                                                phi_2416_ = _e309_;
                                            } else {
                                                phi_2416_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e311_ = phi_2416_;
                                            let _e313_ = bitcast<u32>(_e311_.x);
                                            let _e314_ = (_e313_ & 2139095040u);
                                            if (_e314_ == 2139095040u) {
                                                phi_2428_ = true;
                                            } else {
                                                phi_2428_ = (_e314_ == 0u);
                                            }
                                            let _e318_ = phi_2428_;
                                            let _e322_ = bitcast<u32>(_e311_.y);
                                            let _e323_ = (_e322_ & 2139095040u);
                                            if (_e323_ == 2139095040u) {
                                                phi_2445_ = true;
                                            } else {
                                                phi_2445_ = (_e323_ == 0u);
                                            }
                                            let _e327_ = phi_2445_;
                                            let _e331_ = bitcast<u32>(_e311_.z);
                                            let _e332_ = (_e331_ & 2139095040u);
                                            if (_e332_ == 2139095040u) {
                                                phi_2462_ = true;
                                            } else {
                                                phi_2462_ = (_e332_ == 0u);
                                            }
                                            let _e336_ = phi_2462_;
                                            let _e340_ = bitcast<u32>(_e311_.w);
                                            let _e341_ = (_e340_ & 2139095040u);
                                            if (_e341_ == 2139095040u) {
                                                phi_2479_ = true;
                                            } else {
                                                phi_2479_ = (_e341_ == 0u);
                                            }
                                            let _e345_ = phi_2479_;
                                            if _e137_ {
                                                phi_2571_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e349_ = (_e305_ + 1u);
                                                let _e350_ = (_e349_ < _e95_);
                                                if _e350_ {
                                                    if _e350_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e353_ = inputs.member[_e349_];
                                                    phi_2501_ = _e353_;
                                                } else {
                                                    phi_2501_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e355_ = phi_2501_;
                                                let _e357_ = bitcast<u32>(_e355_.x);
                                                let _e358_ = (_e357_ & 2139095040u);
                                                if (_e358_ == 2139095040u) {
                                                    phi_2513_ = true;
                                                } else {
                                                    phi_2513_ = (_e358_ == 0u);
                                                }
                                                let _e362_ = phi_2513_;
                                                let _e366_ = bitcast<u32>(_e355_.y);
                                                let _e367_ = (_e366_ & 2139095040u);
                                                if (_e367_ == 2139095040u) {
                                                    phi_2530_ = true;
                                                } else {
                                                    phi_2530_ = (_e367_ == 0u);
                                                }
                                                let _e371_ = phi_2530_;
                                                let _e375_ = bitcast<u32>(_e355_.z);
                                                let _e376_ = (_e375_ & 2139095040u);
                                                if (_e376_ == 2139095040u) {
                                                    phi_2547_ = true;
                                                } else {
                                                    phi_2547_ = (_e376_ == 0u);
                                                }
                                                let _e380_ = phi_2547_;
                                                let _e384_ = bitcast<u32>(_e355_.w);
                                                let _e385_ = (_e384_ & 2139095040u);
                                                if (_e385_ == 2139095040u) {
                                                    phi_2564_ = true;
                                                } else {
                                                    phi_2564_ = (_e385_ == 0u);
                                                }
                                                let _e389_ = phi_2564_;
                                                phi_2571_ = vec4<f32>(bitcast<f32>(select(_e357_, 0u, _e362_)), bitcast<f32>(select(_e366_, 0u, _e371_)), bitcast<f32>(select(_e375_, 0u, _e380_)), bitcast<f32>(select(_e384_, 0u, _e389_)));
                                            }
                                            let _e394_ = phi_2571_;
                                            phi_2572_ = _e394_;
                                            phi_2573_ = vec4<f32>(bitcast<f32>(select(_e313_, 0u, _e318_)), bitcast<f32>(select(_e322_, 0u, _e327_)), bitcast<f32>(select(_e331_, 0u, _e336_)), bitcast<f32>(select(_e340_, 0u, _e345_)));
                                            phi_2574_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2575_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e716_ = phi_2572_;
                                        let _e718_ = phi_2573_;
                                        let _e720_ = phi_2574_;
                                        let _e722_ = phi_2575_;
                                        phi_2576_ = _e716_;
                                        phi_2577_ = _e718_;
                                        phi_2578_ = _e720_;
                                        phi_2579_ = _e722_;
                                    } else {
                                        phi_2576_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2577_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2578_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2579_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e724_ = phi_2576_;
                                    let _e726_ = phi_2577_;
                                    let _e728_ = phi_2578_;
                                    let _e730_ = phi_2579_;
                                    if _e294_ {
                                        if _e285_ {
                                            let _e731_ = (_e302_ * _e290_);
                                            if _e137_ {
                                                let _e759_ = (_e731_ < _e97_);
                                                if _e759_ {
                                                    if _e759_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e762_ = mod_inputs.member[_e731_];
                                                    phi_2601_ = _e762_;
                                                } else {
                                                    phi_2601_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e764_ = phi_2601_;
                                                let _e765_ = (_e731_ + 1u);
                                                let _e766_ = (_e765_ < _e97_);
                                                if _e766_ {
                                                    if _e766_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e769_ = mod_inputs.member[_e765_];
                                                    phi_2614_ = _e769_;
                                                } else {
                                                    phi_2614_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e771_ = phi_2614_;
                                                phi_2666_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_2667_ = _e771_;
                                                phi_2668_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_2669_ = _e764_;
                                            } else {
                                                let _e732_ = (_e731_ < _e97_);
                                                if _e732_ {
                                                    if _e732_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e735_ = mod_inputs.member[_e731_];
                                                    phi_2626_ = _e735_;
                                                } else {
                                                    phi_2626_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e737_ = phi_2626_;
                                                let _e738_ = (_e731_ + 1u);
                                                let _e739_ = (_e738_ < _e97_);
                                                if _e739_ {
                                                    if _e739_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e742_ = mod_inputs.member[_e738_];
                                                    phi_2639_ = _e742_;
                                                } else {
                                                    phi_2639_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e744_ = phi_2639_;
                                                let _e745_ = (_e731_ + 2u);
                                                let _e746_ = (_e745_ < _e97_);
                                                if _e746_ {
                                                    if _e746_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e749_ = mod_inputs.member[_e745_];
                                                    phi_2652_ = _e749_;
                                                } else {
                                                    phi_2652_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e751_ = phi_2652_;
                                                let _e752_ = (_e731_ + 3u);
                                                let _e753_ = (_e752_ < _e97_);
                                                if _e753_ {
                                                    if _e753_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e756_ = mod_inputs.member[_e752_];
                                                    phi_2665_ = _e756_;
                                                } else {
                                                    phi_2665_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e758_ = phi_2665_;
                                                phi_2666_ = _e758_;
                                                phi_2667_ = _e751_;
                                                phi_2668_ = _e744_;
                                                phi_2669_ = _e737_;
                                            }
                                            let _e773_ = phi_2666_;
                                            let _e775_ = phi_2667_;
                                            let _e777_ = phi_2668_;
                                            let _e779_ = phi_2669_;
                                            phi_2670_ = _e773_;
                                            phi_2671_ = _e775_;
                                            phi_2672_ = _e777_;
                                            phi_2673_ = _e779_;
                                        } else {
                                            phi_2670_ = vec4<f32>();
                                            phi_2671_ = vec4<f32>();
                                            phi_2672_ = vec4<f32>();
                                            phi_2673_ = vec4<f32>();
                                        }
                                        let _e781_ = phi_2670_;
                                        let _e783_ = phi_2671_;
                                        let _e785_ = phi_2672_;
                                        let _e787_ = phi_2673_;
                                        phi_2675_ = _e781_;
                                        phi_2676_ = _e783_;
                                        phi_2677_ = _e785_;
                                        phi_2678_ = _e787_;
                                        phi_2679_ = select(true, false, _e285_);
                                    } else {
                                        phi_2675_ = vec4<f32>();
                                        phi_2676_ = vec4<f32>();
                                        phi_2677_ = vec4<f32>();
                                        phi_2678_ = vec4<f32>();
                                        phi_2679_ = true;
                                    }
                                    let _e790_ = phi_2675_;
                                    let _e792_ = phi_2676_;
                                    let _e794_ = phi_2677_;
                                    let _e796_ = phi_2678_;
                                    let _e798_ = phi_2679_;
                                    let _e799_ = vec4(_e798_);
                                    let _e800_ = select(_e790_, vec4<f32>(0f, 0f, 0f, 0f), _e799_);
                                    let _e801_ = select(_e792_, vec4<f32>(0f, 0f, 0f, 0f), _e799_);
                                    let _e802_ = select(_e794_, vec4<f32>(0f, 0f, 0f, 0f), _e799_);
                                    let _e803_ = select(_e796_, vec4<f32>(0f, 0f, 0f, 0f), _e799_);
                                    let _e807_ = (((_e131_ * (_e125_ + 1u)) + _e146_) * 4u);
                                    let _e808_ = (_e807_ < _e101_);
                                    if _e808_ {
                                        if _e808_ {
                                        } else {
                                            break;
                                        }
                                        let _e811_ = tile_checkpoints.member[_e807_];
                                        phi_2702_ = _e811_;
                                    } else {
                                        phi_2702_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e813_ = phi_2702_;
                                    let _e814_ = (_e807_ + 1u);
                                    let _e815_ = (_e814_ < _e101_);
                                    if _e815_ {
                                        if _e815_ {
                                        } else {
                                            break;
                                        }
                                        let _e818_ = tile_checkpoints.member[_e814_];
                                        phi_2715_ = _e818_;
                                    } else {
                                        phi_2715_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e820_ = phi_2715_;
                                    let _e821_ = (_e807_ + 2u);
                                    let _e822_ = (_e821_ < _e101_);
                                    if _e822_ {
                                        if _e822_ {
                                        } else {
                                            break;
                                        }
                                        let _e825_ = tile_checkpoints.member[_e821_];
                                        phi_2728_ = _e825_;
                                    } else {
                                        phi_2728_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e827_ = phi_2728_;
                                    let _e828_ = (_e807_ + 3u);
                                    let _e829_ = (_e828_ < _e101_);
                                    if _e829_ {
                                        if _e829_ {
                                        } else {
                                            break;
                                        }
                                        let _e832_ = tile_checkpoints.member[_e828_];
                                        phi_2741_ = _e832_;
                                    } else {
                                        phi_2741_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e834_ = phi_2741_;
                                    phi_19470_ = false;
                                    phi_2743_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2746_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2748_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2750_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2752_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2754_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2756_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2758_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2760_ = 0u;
                                    loop {
                                        let _e836_ = phi_19470_;
                                        let _e838_ = phi_2743_;
                                        let _e840_ = phi_2746_;
                                        let _e842_ = phi_2748_;
                                        let _e844_ = phi_2750_;
                                        let _e846_ = phi_2752_;
                                        let _e848_ = phi_2754_;
                                        let _e850_ = phi_2756_;
                                        let _e852_ = phi_2758_;
                                        let _e854_ = phi_2760_;
                                        local_2_ = _e844_;
                                        local_3_ = _e844_;
                                        local_4_ = _e844_;
                                        local_5_ = _e844_;
                                        local_6_ = _e842_;
                                        local_7_ = _e842_;
                                        local_8_ = _e842_;
                                        local_9_ = _e842_;
                                        local_10_ = _e840_;
                                        local_11_ = _e840_;
                                        local_12_ = _e840_;
                                        local_13_ = _e840_;
                                        local_14_ = _e838_;
                                        local_15_ = _e838_;
                                        local_16_ = _e838_;
                                        local_17_ = _e838_;
                                        local_18_ = _e840_;
                                        local_19_ = _e840_;
                                        local_20_ = _e840_;
                                        local_21_ = _e840_;
                                        local_22_ = _e838_;
                                        local_23_ = _e838_;
                                        local_24_ = _e838_;
                                        local_25_ = _e838_;
                                        local_26_ = _e852_;
                                        local_27_ = _e852_;
                                        local_28_ = _e852_;
                                        local_29_ = _e852_;
                                        local_30_ = _e850_;
                                        local_31_ = _e850_;
                                        local_32_ = _e850_;
                                        local_33_ = _e850_;
                                        local_34_ = _e848_;
                                        local_35_ = _e848_;
                                        local_36_ = _e848_;
                                        local_37_ = _e848_;
                                        local_38_ = _e846_;
                                        local_39_ = _e846_;
                                        local_40_ = _e846_;
                                        local_41_ = _e846_;
                                        let _e855_ = (_e854_ < 4u);
                                        if _e855_ {
                                            let _e856_ = (_e854_ & 3u);
                                            switch bitcast<i32>(_e856_) {
                                                case 0: {
                                                    phi_2778_ = _e154_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2778_ = _e154_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2778_ = _e154_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2778_ = _e154_.w;
                                                    break;
                                                }
                                            }
                                            let _e863_ = phi_2778_;
                                            let _e864_ = bitcast<u32>(_e863_);
                                            let _e865_ = (_e864_ & 2139095040u);
                                            let _e866_ = (_e865_ == 2139095040u);
                                            if _e866_ {
                                                if ((_e864_ & 2147483647u) > 2139095040u) {
                                                    phi_2844_ = 0.00001f;
                                                } else {
                                                    if ((_e864_ & 2147483648u) == 0u) {
                                                        phi_2843_ = 64f;
                                                    } else {
                                                        phi_2843_ = 0.00001f;
                                                    }
                                                    let _e883_ = phi_2843_;
                                                    phi_2844_ = _e883_;
                                                }
                                                let _e885_ = phi_2844_;
                                                phi_2903_ = _e885_;
                                            } else {
                                                if (_e863_ < 0.00001f) {
                                                    phi_2902_ = 0.00001f;
                                                } else {
                                                    if (_e863_ > 64f) {
                                                        phi_2901_ = 64f;
                                                    } else {
                                                        if _e866_ {
                                                            phi_2895_ = true;
                                                        } else {
                                                            phi_2895_ = (_e865_ == 0u);
                                                        }
                                                        let _e871_ = phi_2895_;
                                                        phi_2901_ = bitcast<f32>(select(_e864_, 0u, _e871_));
                                                    }
                                                    let _e875_ = phi_2901_;
                                                    phi_2902_ = _e875_;
                                                }
                                                let _e877_ = phi_2902_;
                                                phi_2903_ = _e877_;
                                            }
                                            let _e887_ = phi_2903_;
                                            switch bitcast<i32>(_e856_) {
                                                case 0: {
                                                    phi_2914_ = _e161_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2914_ = _e161_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2914_ = _e161_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2914_ = _e161_.w;
                                                    break;
                                                }
                                            }
                                            let _e894_ = phi_2914_;
                                            let _e895_ = bitcast<u32>(_e894_);
                                            let _e896_ = (_e895_ & 2139095040u);
                                            let _e897_ = (_e896_ == 2139095040u);
                                            if _e897_ {
                                                if ((_e895_ & 2147483647u) > 2139095040u) {
                                                    phi_2980_ = 0f;
                                                } else {
                                                    if ((_e895_ & 2147483648u) == 0u) {
                                                        phi_2979_ = 8f;
                                                    } else {
                                                        phi_2979_ = 0f;
                                                    }
                                                    let _e914_ = phi_2979_;
                                                    phi_2980_ = _e914_;
                                                }
                                                let _e916_ = phi_2980_;
                                                phi_3039_ = _e916_;
                                            } else {
                                                if (_e894_ < 0f) {
                                                    phi_3038_ = 0f;
                                                } else {
                                                    if (_e894_ > 8f) {
                                                        phi_3037_ = 8f;
                                                    } else {
                                                        if _e897_ {
                                                            phi_3031_ = true;
                                                        } else {
                                                            phi_3031_ = (_e896_ == 0u);
                                                        }
                                                        let _e902_ = phi_3031_;
                                                        phi_3037_ = bitcast<f32>(select(_e895_, 0u, _e902_));
                                                    }
                                                    let _e906_ = phi_3037_;
                                                    phi_3038_ = _e906_;
                                                }
                                                let _e908_ = phi_3038_;
                                                phi_3039_ = _e908_;
                                            }
                                            let _e918_ = phi_3039_;
                                            switch bitcast<i32>(_e856_) {
                                                case 0: {
                                                    phi_3050_ = _e168_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_3050_ = _e168_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_3050_ = _e168_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_3050_ = _e168_.w;
                                                    break;
                                                }
                                            }
                                            let _e925_ = phi_3050_;
                                            let _e926_ = bitcast<u32>(_e925_);
                                            let _e927_ = (_e926_ & 2139095040u);
                                            let _e928_ = (_e927_ == 2139095040u);
                                            if _e928_ {
                                                if ((_e926_ & 2147483647u) > 2139095040u) {
                                                    phi_3117_ = 0f;
                                                } else {
                                                    if ((_e926_ & 2147483648u) == 0u) {
                                                        phi_3116_ = 5f;
                                                    } else {
                                                        phi_3116_ = -5f;
                                                    }
                                                    let _e945_ = phi_3116_;
                                                    phi_3117_ = _e945_;
                                                }
                                                let _e947_ = phi_3117_;
                                                phi_3176_ = _e947_;
                                            } else {
                                                if (_e925_ < -5f) {
                                                    phi_3175_ = -5f;
                                                } else {
                                                    if (_e925_ > 5f) {
                                                        phi_3174_ = 5f;
                                                    } else {
                                                        if _e928_ {
                                                            phi_3168_ = true;
                                                        } else {
                                                            phi_3168_ = (_e927_ == 0u);
                                                        }
                                                        let _e933_ = phi_3168_;
                                                        phi_3174_ = bitcast<f32>(select(_e926_, 0u, _e933_));
                                                    }
                                                    let _e937_ = phi_3174_;
                                                    phi_3175_ = _e937_;
                                                }
                                                let _e939_ = phi_3175_;
                                                phi_3176_ = _e939_;
                                            }
                                            let _e949_ = phi_3176_;
                                            switch bitcast<i32>(_e856_) {
                                                case 0: {
                                                    phi_3187_ = _e175_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_3187_ = _e175_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_3187_ = _e175_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_3187_ = _e175_.w;
                                                    break;
                                                }
                                            }
                                            let _e956_ = phi_3187_;
                                            let _e957_ = bitcast<u32>(_e956_);
                                            let _e958_ = (_e957_ & 2139095040u);
                                            let _e959_ = (_e958_ == 2139095040u);
                                            if _e959_ {
                                                if ((_e957_ & 2147483647u) > 2139095040u) {
                                                    phi_3254_ = 0f;
                                                } else {
                                                    if ((_e957_ & 2147483648u) == 0u) {
                                                        phi_3253_ = 5f;
                                                    } else {
                                                        phi_3253_ = -5f;
                                                    }
                                                    let _e976_ = phi_3253_;
                                                    phi_3254_ = _e976_;
                                                }
                                                let _e978_ = phi_3254_;
                                                phi_3313_ = _e978_;
                                            } else {
                                                if (_e956_ < -5f) {
                                                    phi_3312_ = -5f;
                                                } else {
                                                    if (_e956_ > 5f) {
                                                        phi_3311_ = 5f;
                                                    } else {
                                                        if _e959_ {
                                                            phi_3305_ = true;
                                                        } else {
                                                            phi_3305_ = (_e958_ == 0u);
                                                        }
                                                        let _e964_ = phi_3305_;
                                                        phi_3311_ = bitcast<f32>(select(_e957_, 0u, _e964_));
                                                    }
                                                    let _e968_ = phi_3311_;
                                                    phi_3312_ = _e968_;
                                                }
                                                let _e970_ = phi_3312_;
                                                phi_3313_ = _e970_;
                                            }
                                            let _e980_ = phi_3313_;
                                            switch bitcast<i32>(_e856_) {
                                                case 0: {
                                                    phi_3324_ = _e182_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_3324_ = _e182_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_3324_ = _e182_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_3324_ = _e182_.w;
                                                    break;
                                                }
                                            }
                                            let _e987_ = phi_3324_;
                                            let _e988_ = bitcast<u32>(_e987_);
                                            let _e989_ = (_e988_ & 2139095040u);
                                            let _e990_ = (_e989_ == 2139095040u);
                                            if _e990_ {
                                                if ((_e988_ & 2147483647u) > 2139095040u) {
                                                    phi_3390_ = 0f;
                                                } else {
                                                    if ((_e988_ & 2147483648u) == 0u) {
                                                        phi_3389_ = 16f;
                                                    } else {
                                                        phi_3389_ = 0f;
                                                    }
                                                    let _e1007_ = phi_3389_;
                                                    phi_3390_ = _e1007_;
                                                }
                                                let _e1009_ = phi_3390_;
                                                phi_3449_ = _e1009_;
                                            } else {
                                                if (_e987_ < 0f) {
                                                    phi_3448_ = 0f;
                                                } else {
                                                    if (_e987_ > 16f) {
                                                        phi_3447_ = 16f;
                                                    } else {
                                                        if _e990_ {
                                                            phi_3441_ = true;
                                                        } else {
                                                            phi_3441_ = (_e989_ == 0u);
                                                        }
                                                        let _e995_ = phi_3441_;
                                                        phi_3447_ = bitcast<f32>(select(_e988_, 0u, _e995_));
                                                    }
                                                    let _e999_ = phi_3447_;
                                                    phi_3448_ = _e999_;
                                                }
                                                let _e1001_ = phi_3448_;
                                                phi_3449_ = _e1001_;
                                            }
                                            let _e1011_ = phi_3449_;
                                            if _e294_ {
                                                switch bitcast<i32>(_e856_) {
                                                    case 0: {
                                                        phi_3463_ = _e726_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3463_ = _e726_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3463_ = _e726_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3463_ = _e726_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1018_ = phi_3463_;
                                                phi_3464_ = _e1018_;
                                            } else {
                                                phi_3464_ = 0f;
                                            }
                                            let _e1020_ = phi_3464_;
                                            if _e294_ {
                                                if _e137_ {
                                                    phi_3482_ = f32();
                                                } else {
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_3481_ = _e724_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3481_ = _e724_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3481_ = _e724_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3481_ = _e724_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1027_ = phi_3481_;
                                                    phi_3482_ = _e1027_;
                                                }
                                                let _e1029_ = phi_3482_;
                                                phi_3483_ = _e1029_;
                                            } else {
                                                phi_3483_ = f32();
                                            }
                                            let _e1031_ = phi_3483_;
                                            let _e1033_ = select(_e1031_, 0f, select(true, _e137_, _e294_));
                                            if _e285_ {
                                                if (_e949_ == 0f) {
                                                    let _e1035_ = (_e980_ == 0f);
                                                    if _e1035_ {
                                                        phi_3501_ = (_e1011_ == 0f);
                                                    } else {
                                                        phi_3501_ = bool();
                                                    }
                                                    let _e1038_ = phi_3501_;
                                                    phi_3503_ = _e1038_;
                                                    phi_3504_ = select(true, false, _e1035_);
                                                } else {
                                                    phi_3503_ = bool();
                                                    phi_3504_ = true;
                                                }
                                                let _e1041_ = phi_3503_;
                                                let _e1043_ = phi_3504_;
                                                let _e1044_ = select(_e1041_, false, _e1043_);
                                                if _e1044_ {
                                                    phi_19817_ = _e836_;
                                                    phi_6235_ = vec4<f32>();
                                                    phi_6236_ = vec4<f32>();
                                                    phi_6237_ = vec4<f32>();
                                                    phi_6238_ = vec4<f32>();
                                                    phi_6239_ = vec4<f32>();
                                                    phi_6240_ = vec4<f32>();
                                                    phi_6241_ = vec4<f32>();
                                                    phi_6242_ = vec4<f32>();
                                                } else {
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_3522_ = _e803_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3522_ = _e803_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3522_ = _e803_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3522_ = _e803_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1051_ = phi_3522_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_3533_ = _e801_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3533_ = _e801_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3533_ = _e801_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3533_ = _e801_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1058_ = phi_3533_;
                                                    let _e1059_ = bitcast<u32>(_e1051_);
                                                    let _e1060_ = (_e1059_ & 2139095040u);
                                                    let _e1061_ = (_e1060_ == 2139095040u);
                                                    if _e1061_ {
                                                        if ((_e1059_ & 2147483647u) > 2139095040u) {
                                                            phi_3600_ = 0f;
                                                        } else {
                                                            if ((_e1059_ & 2147483648u) == 0u) {
                                                                phi_3599_ = 64f;
                                                            } else {
                                                                phi_3599_ = -64f;
                                                            }
                                                            let _e1078_ = phi_3599_;
                                                            phi_3600_ = _e1078_;
                                                        }
                                                        let _e1080_ = phi_3600_;
                                                        phi_3659_ = _e1080_;
                                                    } else {
                                                        if (_e1051_ < -64f) {
                                                            phi_3658_ = -64f;
                                                        } else {
                                                            if (_e1051_ > 64f) {
                                                                phi_3657_ = 64f;
                                                            } else {
                                                                if _e1061_ {
                                                                    phi_3651_ = true;
                                                                } else {
                                                                    phi_3651_ = (_e1060_ == 0u);
                                                                }
                                                                let _e1066_ = phi_3651_;
                                                                phi_3657_ = bitcast<f32>(select(_e1059_, 0u, _e1066_));
                                                            }
                                                            let _e1070_ = phi_3657_;
                                                            phi_3658_ = _e1070_;
                                                        }
                                                        let _e1072_ = phi_3658_;
                                                        phi_3659_ = _e1072_;
                                                    }
                                                    let _e1082_ = phi_3659_;
                                                    let _e1083_ = bitcast<u32>(_e1058_);
                                                    let _e1084_ = (_e1083_ & 2139095040u);
                                                    let _e1085_ = (_e1084_ == 2139095040u);
                                                    if _e1085_ {
                                                        if ((_e1083_ & 2147483647u) > 2139095040u) {
                                                            phi_3726_ = 0f;
                                                        } else {
                                                            if ((_e1083_ & 2147483648u) == 0u) {
                                                                phi_3725_ = 64f;
                                                            } else {
                                                                phi_3725_ = -64f;
                                                            }
                                                            let _e1102_ = phi_3725_;
                                                            phi_3726_ = _e1102_;
                                                        }
                                                        let _e1104_ = phi_3726_;
                                                        phi_3785_ = _e1104_;
                                                    } else {
                                                        if (_e1058_ < -64f) {
                                                            phi_3784_ = -64f;
                                                        } else {
                                                            if (_e1058_ > 64f) {
                                                                phi_3783_ = 64f;
                                                            } else {
                                                                if _e1085_ {
                                                                    phi_3777_ = true;
                                                                } else {
                                                                    phi_3777_ = (_e1084_ == 0u);
                                                                }
                                                                let _e1090_ = phi_3777_;
                                                                phi_3783_ = bitcast<f32>(select(_e1083_, 0u, _e1090_));
                                                            }
                                                            let _e1094_ = phi_3783_;
                                                            phi_3784_ = _e1094_;
                                                        }
                                                        let _e1096_ = phi_3784_;
                                                        phi_3785_ = _e1096_;
                                                    }
                                                    let _e1106_ = phi_3785_;
                                                    let _e1109_ = ((_e949_ * _e1082_) + (_e980_ * _e1106_));
                                                    let _e1111_ = select(-5f, _e1109_, (_e1109_ >= -5f));
                                                    let _e1113_ = select(5f, _e1111_, (_e1111_ <= 5f));
                                                    let _e1115_ = bitcast<u32>((_e1113_ + 12582912f));
                                                    let _e1119_ = (_e1113_ - f32((bitcast<i32>(_e1115_) - 1262485504i)));
                                                    let _e1135_ = (_e887_ * (bitcast<f32>(((_e1115_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1119_)) * _e1119_)) * _e1119_)) * _e1119_)) * _e1119_))));
                                                    let _e1136_ = bitcast<u32>(_e1135_);
                                                    let _e1137_ = (_e1136_ & 2139095040u);
                                                    let _e1138_ = (_e1137_ == 2139095040u);
                                                    if _e1138_ {
                                                        if ((_e1136_ & 2147483647u) > 2139095040u) {
                                                            phi_3893_ = 0.00001f;
                                                        } else {
                                                            if ((_e1136_ & 2147483648u) == 0u) {
                                                                phi_3892_ = 64f;
                                                            } else {
                                                                phi_3892_ = 0.00001f;
                                                            }
                                                            let _e1155_ = phi_3892_;
                                                            phi_3893_ = _e1155_;
                                                        }
                                                        let _e1157_ = phi_3893_;
                                                        phi_3952_ = _e1157_;
                                                    } else {
                                                        if (_e1135_ < 0.00001f) {
                                                            phi_3951_ = 0.00001f;
                                                        } else {
                                                            if (_e1135_ > 64f) {
                                                                phi_3950_ = 64f;
                                                            } else {
                                                                if _e1138_ {
                                                                    phi_3944_ = true;
                                                                } else {
                                                                    phi_3944_ = (_e1137_ == 0u);
                                                                }
                                                                let _e1143_ = phi_3944_;
                                                                phi_3950_ = bitcast<f32>(select(_e1136_, 0u, _e1143_));
                                                            }
                                                            let _e1147_ = phi_3950_;
                                                            phi_3951_ = _e1147_;
                                                        }
                                                        let _e1149_ = phi_3951_;
                                                        phi_3952_ = _e1149_;
                                                    }
                                                    let _e1159_ = phi_3952_;
                                                    let _e1163_ = (_e918_ + (_e1011_ * select(0f, _e1082_, (_e1082_ > 0f))));
                                                    let _e1164_ = bitcast<u32>(_e1163_);
                                                    let _e1165_ = (_e1164_ & 2139095040u);
                                                    let _e1166_ = (_e1165_ == 2139095040u);
                                                    if _e1166_ {
                                                        if ((_e1164_ & 2147483647u) > 2139095040u) {
                                                            phi_4029_ = 0f;
                                                        } else {
                                                            if ((_e1164_ & 2147483648u) == 0u) {
                                                                phi_4028_ = 64f;
                                                            } else {
                                                                phi_4028_ = 0f;
                                                            }
                                                            let _e1183_ = phi_4028_;
                                                            phi_4029_ = _e1183_;
                                                        }
                                                        let _e1185_ = phi_4029_;
                                                        phi_4088_ = _e1185_;
                                                    } else {
                                                        if (_e1163_ < 0f) {
                                                            phi_4087_ = 0f;
                                                        } else {
                                                            if (_e1163_ > 64f) {
                                                                phi_4086_ = 64f;
                                                            } else {
                                                                if _e1166_ {
                                                                    phi_4080_ = true;
                                                                } else {
                                                                    phi_4080_ = (_e1165_ == 0u);
                                                                }
                                                                let _e1171_ = phi_4080_;
                                                                phi_4086_ = bitcast<f32>(select(_e1164_, 0u, _e1171_));
                                                            }
                                                            let _e1175_ = phi_4086_;
                                                            phi_4087_ = _e1175_;
                                                        }
                                                        let _e1177_ = phi_4087_;
                                                        phi_4088_ = _e1177_;
                                                    }
                                                    let _e1187_ = phi_4088_;
                                                    let _e1190_ = (1f + (_e1159_ * (_e1159_ + _e1187_)));
                                                    let _e1193_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1190_)));
                                                    let _e1197_ = (_e1193_ + (_e1193_ * (1f - (_e1190_ * _e1193_))));
                                                    let _e1201_ = (_e1197_ + (_e1197_ * (1f - (_e1190_ * _e1197_))));
                                                    let _e1202_ = (_e1159_ * _e1201_);
                                                    let _e1203_ = (_e1159_ * _e1202_);
                                                    if _e294_ {
                                                        let _e1204_ = (_e1202_ + _e1202_);
                                                        let _e1205_ = (_e1203_ + _e1203_);
                                                        phi_4118_ = type_25_(((_e1201_ + _e1201_) - 1f), -(_e1204_), _e1204_, (1f - _e1205_), (_e1204_ * _e1020_), (_e1205_ * _e1020_));
                                                    } else {
                                                        phi_4118_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1214_ = phi_4118_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_4129_ = _e813_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4129_ = _e813_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4129_ = _e813_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4129_ = _e813_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1221_ = phi_4129_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_4140_ = _e820_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4140_ = _e820_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4140_ = _e820_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4140_ = _e820_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1228_ = phi_4140_;
                                                    let _e1230_ = (_e111_ & 255u);
                                                    let _e1232_ = (_e1230_ >> bitcast<u32>(1i));
                                                    let _e1234_ = ((_e1230_ & 1u) != 0u);
                                                    if _e1234_ {
                                                    } else {
                                                        let _e1235_ = (_e1232_ & 127u);
                                                        if (_e1235_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1235_] = _e1214_.member;
                                                        let _e1240_ = (128u + _e1235_);
                                                        if (_e1240_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1240_] = _e1214_.member_1_;
                                                        let _e1244_ = (256u + _e1235_);
                                                        if (_e1244_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1244_] = _e1214_.member_2_;
                                                        let _e1248_ = (384u + _e1235_);
                                                        if (_e1248_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1248_] = _e1214_.member_3_;
                                                        let _e1252_ = (512u + _e1235_);
                                                        if (_e1252_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1252_] = _e1214_.member_4_;
                                                        let _e1256_ = (640u + _e1235_);
                                                        if (_e1256_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1256_] = _e1214_.member_5_;
                                                    }
                                                    workgroupBarrier();
                                                    if _e1234_ {
                                                        let _e1259_ = (_e1232_ & 127u);
                                                        if (_e1259_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1262_ = scan_scratch[_e1259_];
                                                        let _e1263_ = (128u + _e1259_);
                                                        if (_e1263_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1266_ = scan_scratch[_e1263_];
                                                        let _e1267_ = (256u + _e1259_);
                                                        if (_e1267_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1270_ = scan_scratch[_e1267_];
                                                        let _e1271_ = (384u + _e1259_);
                                                        if (_e1271_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1274_ = scan_scratch[_e1271_];
                                                        let _e1275_ = (512u + _e1259_);
                                                        if (_e1275_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1278_ = scan_scratch[_e1275_];
                                                        let _e1279_ = (640u + _e1259_);
                                                        if (_e1279_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1282_ = scan_scratch[_e1279_];
                                                        phi_4286_ = type_25_(((_e1214_.member * _e1262_) + (_e1214_.member_1_ * _e1270_)), ((_e1214_.member * _e1266_) + (_e1214_.member_1_ * _e1274_)), ((_e1214_.member_2_ * _e1262_) + (_e1214_.member_3_ * _e1270_)), ((_e1214_.member_2_ * _e1266_) + (_e1214_.member_3_ * _e1274_)), (((_e1214_.member * _e1278_) + (_e1214_.member_1_ * _e1282_)) + _e1214_.member_4_), (((_e1214_.member_2_ * _e1278_) + (_e1214_.member_3_ * _e1282_)) + _e1214_.member_5_));
                                                        phi_4287_ = type_25_(_e1262_, _e1266_, _e1270_, _e1274_, _e1278_, _e1282_);
                                                    } else {
                                                        phi_4286_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        phi_4287_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1312_ = phi_4286_;
                                                    let _e1314_ = phi_4287_;
                                                    workgroupBarrier();
                                                    if _e1234_ {
                                                        let _e1315_ = (_e1232_ & 127u);
                                                        if (_e1315_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1315_] = _e1312_.member;
                                                        let _e1320_ = (128u + _e1315_);
                                                        if (_e1320_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1320_] = _e1312_.member_1_;
                                                        let _e1324_ = (256u + _e1315_);
                                                        if (_e1324_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1324_] = _e1312_.member_2_;
                                                        let _e1328_ = (384u + _e1315_);
                                                        if (_e1328_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1328_] = _e1312_.member_3_;
                                                        let _e1332_ = (512u + _e1315_);
                                                        if (_e1332_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1332_] = _e1312_.member_4_;
                                                        let _e1336_ = (640u + _e1315_);
                                                        if (_e1336_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1336_] = _e1312_.member_5_;
                                                    }
                                                    workgroupBarrier();
                                                    let _e1339_ = (_e1230_ < 128u);
                                                    if _e1339_ {
                                                        let _e1340_ = (_e1230_ & 127u);
                                                        if (_e1340_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1343_ = scan_scratch[_e1340_];
                                                        let _e1344_ = (128u + _e1340_);
                                                        if (_e1344_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1347_ = scan_scratch[_e1344_];
                                                        let _e1348_ = (256u + _e1340_);
                                                        if (_e1348_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1351_ = scan_scratch[_e1348_];
                                                        let _e1352_ = (384u + _e1340_);
                                                        if (_e1352_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1355_ = scan_scratch[_e1352_];
                                                        let _e1356_ = (512u + _e1340_);
                                                        if (_e1356_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1359_ = scan_scratch[_e1356_];
                                                        let _e1360_ = (640u + _e1340_);
                                                        if (_e1360_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1363_ = scan_scratch[_e1360_];
                                                        phi_4393_ = type_25_(_e1343_, _e1347_, _e1351_, _e1355_, _e1359_, _e1363_);
                                                    } else {
                                                        phi_4393_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1366_ = phi_4393_;
                                                    phi_4395_ = 1u;
                                                    phi_4398_ = _e1366_;
                                                    loop {
                                                        let _e1368_ = phi_4395_;
                                                        let _e1370_ = phi_4398_;
                                                        let _e1371_ = (_e1368_ < 128u);
                                                        if _e1371_ {
                                                            if _e1339_ {
                                                                let _e1372_ = (_e1230_ >= _e1368_);
                                                                if _e1372_ {
                                                                    let _e1374_ = ((_e1230_ - _e1368_) & 127u);
                                                                    if (_e1374_ < 1024u) {
                                                                    } else {
                                                                        phi_19402_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1377_ = scan_scratch[_e1374_];
                                                                    let _e1378_ = (128u + _e1374_);
                                                                    if (_e1378_ < 1024u) {
                                                                    } else {
                                                                        phi_19402_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1381_ = scan_scratch[_e1378_];
                                                                    let _e1382_ = (256u + _e1374_);
                                                                    if (_e1382_ < 1024u) {
                                                                    } else {
                                                                        phi_19402_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1385_ = scan_scratch[_e1382_];
                                                                    let _e1386_ = (384u + _e1374_);
                                                                    if (_e1386_ < 1024u) {
                                                                    } else {
                                                                        phi_19402_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1389_ = scan_scratch[_e1386_];
                                                                    let _e1390_ = (512u + _e1374_);
                                                                    if (_e1390_ < 1024u) {
                                                                    } else {
                                                                        phi_19402_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1393_ = scan_scratch[_e1390_];
                                                                    let _e1394_ = (640u + _e1374_);
                                                                    if (_e1394_ < 1024u) {
                                                                    } else {
                                                                        phi_19402_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1397_ = scan_scratch[_e1394_];
                                                                    phi_4498_ = type_25_(((_e1370_.member * _e1377_) + (_e1370_.member_1_ * _e1385_)), ((_e1370_.member * _e1381_) + (_e1370_.member_1_ * _e1389_)), ((_e1370_.member_2_ * _e1377_) + (_e1370_.member_3_ * _e1385_)), ((_e1370_.member_2_ * _e1381_) + (_e1370_.member_3_ * _e1389_)), (((_e1370_.member * _e1393_) + (_e1370_.member_1_ * _e1397_)) + _e1370_.member_4_), (((_e1370_.member_2_ * _e1393_) + (_e1370_.member_3_ * _e1397_)) + _e1370_.member_5_));
                                                                } else {
                                                                    phi_4498_ = type_25_();
                                                                }
                                                                let _e1426_ = phi_4498_;
                                                                phi_4500_ = _e1426_;
                                                                phi_4501_ = select(true, false, _e1372_);
                                                            } else {
                                                                phi_4500_ = type_25_();
                                                                phi_4501_ = true;
                                                            }
                                                            let _e1429_ = phi_4500_;
                                                            let _e1431_ = phi_4501_;
                                                            if _e1431_ {
                                                                phi_4505_ = _e1370_;
                                                            } else {
                                                                phi_4505_ = _e1429_;
                                                            }
                                                            let _e1433_ = phi_4505_;
                                                            workgroupBarrier();
                                                            if _e1339_ {
                                                                let _e1434_ = (_e1230_ & 127u);
                                                                if (_e1434_ < 1024u) {
                                                                } else {
                                                                    phi_19402_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1434_] = _e1433_.member;
                                                                let _e1439_ = (128u + _e1434_);
                                                                if (_e1439_ < 1024u) {
                                                                } else {
                                                                    phi_19402_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1439_] = _e1433_.member_1_;
                                                                let _e1443_ = (256u + _e1434_);
                                                                if (_e1443_ < 1024u) {
                                                                } else {
                                                                    phi_19402_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1443_] = _e1433_.member_2_;
                                                                let _e1447_ = (384u + _e1434_);
                                                                if (_e1447_ < 1024u) {
                                                                } else {
                                                                    phi_19402_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1447_] = _e1433_.member_3_;
                                                                let _e1451_ = (512u + _e1434_);
                                                                if (_e1451_ < 1024u) {
                                                                } else {
                                                                    phi_19402_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1451_] = _e1433_.member_4_;
                                                                let _e1455_ = (640u + _e1434_);
                                                                if (_e1455_ < 1024u) {
                                                                } else {
                                                                    phi_19402_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1455_] = _e1433_.member_5_;
                                                                phi_4558_ = _e1433_;
                                                            } else {
                                                                phi_4558_ = _e1370_;
                                                            }
                                                            let _e1459_ = phi_4558_;
                                                            workgroupBarrier();
                                                            phi_4396_ = (_e1368_ << bitcast<u32>(1i));
                                                            phi_4399_ = _e1459_;
                                                        } else {
                                                            phi_4396_ = u32();
                                                            phi_4399_ = type_25_();
                                                        }
                                                        let _e1463_ = phi_4396_;
                                                        let _e1465_ = phi_4399_;
                                                        phi_4395_ = _e1463_;
                                                        phi_4398_ = _e1465_;
                                                        phi_19402_ = _e836_;
                                                        if !(_e1371_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e1468_ = phi_19402_;
                                                    phi_19849_ = _e1468_;
                                                    if _e1468_ {
                                                        break;
                                                    }
                                                    let _e1469_ = (_e1232_ == 0u);
                                                    if _e1469_ {
                                                        phi_4622_ = array<f32, 2>(_e1221_, _e1228_);
                                                    } else {
                                                        let _e1471_ = ((_e1232_ - 1u) & 127u);
                                                        if (_e1471_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1474_ = scan_scratch[_e1471_];
                                                        let _e1475_ = (128u + _e1471_);
                                                        if (_e1475_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1478_ = scan_scratch[_e1475_];
                                                        let _e1479_ = (256u + _e1471_);
                                                        if (_e1479_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1482_ = scan_scratch[_e1479_];
                                                        let _e1483_ = (384u + _e1471_);
                                                        if (_e1483_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1486_ = scan_scratch[_e1483_];
                                                        let _e1487_ = (512u + _e1471_);
                                                        if (_e1487_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1490_ = scan_scratch[_e1487_];
                                                        let _e1491_ = (640u + _e1471_);
                                                        if (_e1491_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e1494_ = scan_scratch[_e1491_];
                                                        phi_4622_ = array<f32, 2>((((_e1474_ * _e1221_) + (_e1478_ * _e1228_)) + _e1490_), (((_e1482_ * _e1221_) + (_e1486_ * _e1228_)) + _e1494_));
                                                    }
                                                    let _e1505_ = phi_4622_;
                                                    if _e1234_ {
                                                        phi_4645_ = array<f32, 2>((((_e1314_.member * _e1505_[0]) + (_e1314_.member_1_ * _e1505_[1])) + _e1314_.member_4_), (((_e1314_.member_2_ * _e1505_[0]) + (_e1314_.member_3_ * _e1505_[1])) + _e1314_.member_5_));
                                                    } else {
                                                        phi_4645_ = _e1505_;
                                                    }
                                                    let _e1524_ = phi_4645_;
                                                    workgroupBarrier();
                                                    let _e1525_ = (_e300_ == 0u);
                                                    if _e1525_ {
                                                        phi_4704_ = 0u;
                                                    } else {
                                                        if (_e300_ <= 256u) {
                                                            phi_4703_ = (_e300_ - 1u);
                                                        } else {
                                                            phi_4703_ = 255u;
                                                        }
                                                        let _e1529_ = phi_4703_;
                                                        phi_4704_ = _e1529_;
                                                    }
                                                    let _e1531_ = phi_4704_;
                                                    if _e1525_ {
                                                        if (_e1230_ == 0u) {
                                                            scan_scratch[0] = _e1221_;
                                                            scan_scratch[1] = _e1228_;
                                                        }
                                                    } else {
                                                        if (_e1230_ == _e1531_) {
                                                            let _e1549_ = bitcast<u32>((((_e1214_.member * _e1524_[0]) + (_e1214_.member_1_ * _e1524_[1])) + _e1214_.member_4_));
                                                            let _e1550_ = (_e1549_ & 2139095040u);
                                                            if (_e1550_ == 2139095040u) {
                                                                phi_4747_ = true;
                                                            } else {
                                                                phi_4747_ = (_e1550_ == 0u);
                                                            }
                                                            let _e1554_ = phi_4747_;
                                                            scan_scratch[0] = bitcast<f32>(select(_e1549_, 0u, _e1554_));
                                                            let _e1558_ = bitcast<u32>((((_e1214_.member_2_ * _e1524_[0]) + (_e1214_.member_3_ * _e1524_[1])) + _e1214_.member_5_));
                                                            let _e1559_ = (_e1558_ & 2139095040u);
                                                            if (_e1559_ == 2139095040u) {
                                                                phi_4764_ = true;
                                                            } else {
                                                                phi_4764_ = (_e1559_ == 0u);
                                                            }
                                                            let _e1563_ = phi_4764_;
                                                            scan_scratch[1] = bitcast<f32>(select(_e1558_, 0u, _e1563_));
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_4786_ = vec4<f32>(_e1524_[0], _e852_.y, _e852_.z, _e852_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4786_ = vec4<f32>(_e852_.x, _e1524_[0], _e852_.z, _e852_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4786_ = vec4<f32>(_e852_.x, _e852_.y, _e1524_[0], _e852_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4786_ = vec4<f32>(_e852_.x, _e852_.y, _e852_.z, _e1524_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e1593_ = phi_4786_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_4798_ = vec4<f32>(_e1524_[1], _e850_.y, _e850_.z, _e850_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4798_ = vec4<f32>(_e850_.x, _e1524_[1], _e850_.z, _e850_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4798_ = vec4<f32>(_e850_.x, _e850_.y, _e1524_[1], _e850_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4798_ = vec4<f32>(_e850_.x, _e850_.y, _e850_.z, _e1524_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e1617_ = phi_4798_;
                                                    if _e294_ {
                                                        let _e1618_ = (_e1020_ - _e1524_[1]);
                                                        let _e1622_ = bitcast<u32>(((_e1201_ * _e1524_[0]) + (_e1202_ * _e1618_)));
                                                        let _e1623_ = (_e1622_ & 2139095040u);
                                                        if (_e1623_ == 2139095040u) {
                                                            phi_4818_ = true;
                                                        } else {
                                                            phi_4818_ = (_e1623_ == 0u);
                                                        }
                                                        let _e1627_ = phi_4818_;
                                                        let _e1629_ = bitcast<f32>(select(_e1622_, 0u, _e1627_));
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_4834_ = vec4<f32>(_e1629_, _e842_.y, _e842_.z, _e842_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4834_ = vec4<f32>(_e842_.x, _e1629_, _e842_.z, _e842_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4834_ = vec4<f32>(_e842_.x, _e842_.y, _e1629_, _e842_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4834_ = vec4<f32>(_e842_.x, _e842_.y, _e842_.z, _e1629_);
                                                                break;
                                                            }
                                                        }
                                                        let _e1652_ = phi_4834_;
                                                        let _e1657_ = bitcast<u32>(((_e1524_[1] + (_e1202_ * _e1524_[0])) + (_e1203_ * _e1618_)));
                                                        let _e1658_ = (_e1657_ & 2139095040u);
                                                        if (_e1658_ == 2139095040u) {
                                                            phi_4851_ = true;
                                                        } else {
                                                            phi_4851_ = (_e1658_ == 0u);
                                                        }
                                                        let _e1662_ = phi_4851_;
                                                        let _e1664_ = bitcast<f32>(select(_e1657_, 0u, _e1662_));
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_4867_ = vec4<f32>(_e1664_, _e844_.y, _e844_.z, _e844_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4867_ = vec4<f32>(_e844_.x, _e1664_, _e844_.z, _e844_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4867_ = vec4<f32>(_e844_.x, _e844_.y, _e1664_, _e844_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4867_ = vec4<f32>(_e844_.x, _e844_.y, _e844_.z, _e1664_);
                                                                break;
                                                            }
                                                        }
                                                        let _e1687_ = phi_4867_;
                                                        phi_4868_ = _e1652_;
                                                        phi_4869_ = _e1687_;
                                                    } else {
                                                        phi_4868_ = _e842_;
                                                        phi_4869_ = _e844_;
                                                    }
                                                    let _e1689_ = phi_4868_;
                                                    let _e1691_ = phi_4869_;
                                                    if _e137_ {
                                                        phi_19818_ = _e1468_;
                                                        phi_6231_ = _e838_;
                                                        phi_6232_ = _e840_;
                                                        phi_6233_ = _e846_;
                                                        phi_6234_ = _e848_;
                                                    } else {
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_4883_ = _e802_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4883_ = _e802_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4883_ = _e802_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4883_ = _e802_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1698_ = phi_4883_;
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_4894_ = _e800_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4894_ = _e800_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4894_ = _e800_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4894_ = _e800_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1705_ = phi_4894_;
                                                        let _e1706_ = bitcast<u32>(_e1698_);
                                                        let _e1707_ = (_e1706_ & 2139095040u);
                                                        let _e1708_ = (_e1707_ == 2139095040u);
                                                        if _e1708_ {
                                                            if ((_e1706_ & 2147483647u) > 2139095040u) {
                                                                phi_4961_ = 0f;
                                                            } else {
                                                                if ((_e1706_ & 2147483648u) == 0u) {
                                                                    phi_4960_ = 64f;
                                                                } else {
                                                                    phi_4960_ = -64f;
                                                                }
                                                                let _e1725_ = phi_4960_;
                                                                phi_4961_ = _e1725_;
                                                            }
                                                            let _e1727_ = phi_4961_;
                                                            phi_5020_ = _e1727_;
                                                        } else {
                                                            if (_e1698_ < -64f) {
                                                                phi_5019_ = -64f;
                                                            } else {
                                                                if (_e1698_ > 64f) {
                                                                    phi_5018_ = 64f;
                                                                } else {
                                                                    if _e1708_ {
                                                                        phi_5012_ = true;
                                                                    } else {
                                                                        phi_5012_ = (_e1707_ == 0u);
                                                                    }
                                                                    let _e1713_ = phi_5012_;
                                                                    phi_5018_ = bitcast<f32>(select(_e1706_, 0u, _e1713_));
                                                                }
                                                                let _e1717_ = phi_5018_;
                                                                phi_5019_ = _e1717_;
                                                            }
                                                            let _e1719_ = phi_5019_;
                                                            phi_5020_ = _e1719_;
                                                        }
                                                        let _e1729_ = phi_5020_;
                                                        let _e1730_ = bitcast<u32>(_e1705_);
                                                        let _e1731_ = (_e1730_ & 2139095040u);
                                                        let _e1732_ = (_e1731_ == 2139095040u);
                                                        if _e1732_ {
                                                            if ((_e1730_ & 2147483647u) > 2139095040u) {
                                                                phi_5087_ = 0f;
                                                            } else {
                                                                if ((_e1730_ & 2147483648u) == 0u) {
                                                                    phi_5086_ = 64f;
                                                                } else {
                                                                    phi_5086_ = -64f;
                                                                }
                                                                let _e1749_ = phi_5086_;
                                                                phi_5087_ = _e1749_;
                                                            }
                                                            let _e1751_ = phi_5087_;
                                                            phi_5146_ = _e1751_;
                                                        } else {
                                                            if (_e1705_ < -64f) {
                                                                phi_5145_ = -64f;
                                                            } else {
                                                                if (_e1705_ > 64f) {
                                                                    phi_5144_ = 64f;
                                                                } else {
                                                                    if _e1732_ {
                                                                        phi_5138_ = true;
                                                                    } else {
                                                                        phi_5138_ = (_e1731_ == 0u);
                                                                    }
                                                                    let _e1737_ = phi_5138_;
                                                                    phi_5144_ = bitcast<f32>(select(_e1730_, 0u, _e1737_));
                                                                }
                                                                let _e1741_ = phi_5144_;
                                                                phi_5145_ = _e1741_;
                                                            }
                                                            let _e1743_ = phi_5145_;
                                                            phi_5146_ = _e1743_;
                                                        }
                                                        let _e1753_ = phi_5146_;
                                                        let _e1756_ = ((_e949_ * _e1729_) + (_e980_ * _e1753_));
                                                        let _e1758_ = select(-5f, _e1756_, (_e1756_ >= -5f));
                                                        let _e1760_ = select(5f, _e1758_, (_e1758_ <= 5f));
                                                        let _e1762_ = bitcast<u32>((_e1760_ + 12582912f));
                                                        let _e1766_ = (_e1760_ - f32((bitcast<i32>(_e1762_) - 1262485504i)));
                                                        let _e1782_ = (_e887_ * (bitcast<f32>(((_e1762_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1766_)) * _e1766_)) * _e1766_)) * _e1766_)) * _e1766_))));
                                                        let _e1783_ = bitcast<u32>(_e1782_);
                                                        let _e1784_ = (_e1783_ & 2139095040u);
                                                        let _e1785_ = (_e1784_ == 2139095040u);
                                                        if _e1785_ {
                                                            if ((_e1783_ & 2147483647u) > 2139095040u) {
                                                                phi_5254_ = 0.00001f;
                                                            } else {
                                                                if ((_e1783_ & 2147483648u) == 0u) {
                                                                    phi_5253_ = 64f;
                                                                } else {
                                                                    phi_5253_ = 0.00001f;
                                                                }
                                                                let _e1802_ = phi_5253_;
                                                                phi_5254_ = _e1802_;
                                                            }
                                                            let _e1804_ = phi_5254_;
                                                            phi_5313_ = _e1804_;
                                                        } else {
                                                            if (_e1782_ < 0.00001f) {
                                                                phi_5312_ = 0.00001f;
                                                            } else {
                                                                if (_e1782_ > 64f) {
                                                                    phi_5311_ = 64f;
                                                                } else {
                                                                    if _e1785_ {
                                                                        phi_5305_ = true;
                                                                    } else {
                                                                        phi_5305_ = (_e1784_ == 0u);
                                                                    }
                                                                    let _e1790_ = phi_5305_;
                                                                    phi_5311_ = bitcast<f32>(select(_e1783_, 0u, _e1790_));
                                                                }
                                                                let _e1794_ = phi_5311_;
                                                                phi_5312_ = _e1794_;
                                                            }
                                                            let _e1796_ = phi_5312_;
                                                            phi_5313_ = _e1796_;
                                                        }
                                                        let _e1806_ = phi_5313_;
                                                        let _e1810_ = (_e918_ + (_e1011_ * select(0f, _e1729_, (_e1729_ > 0f))));
                                                        let _e1811_ = bitcast<u32>(_e1810_);
                                                        let _e1812_ = (_e1811_ & 2139095040u);
                                                        let _e1813_ = (_e1812_ == 2139095040u);
                                                        if _e1813_ {
                                                            if ((_e1811_ & 2147483647u) > 2139095040u) {
                                                                phi_5390_ = 0f;
                                                            } else {
                                                                if ((_e1811_ & 2147483648u) == 0u) {
                                                                    phi_5389_ = 64f;
                                                                } else {
                                                                    phi_5389_ = 0f;
                                                                }
                                                                let _e1830_ = phi_5389_;
                                                                phi_5390_ = _e1830_;
                                                            }
                                                            let _e1832_ = phi_5390_;
                                                            phi_5449_ = _e1832_;
                                                        } else {
                                                            if (_e1810_ < 0f) {
                                                                phi_5448_ = 0f;
                                                            } else {
                                                                if (_e1810_ > 64f) {
                                                                    phi_5447_ = 64f;
                                                                } else {
                                                                    if _e1813_ {
                                                                        phi_5441_ = true;
                                                                    } else {
                                                                        phi_5441_ = (_e1812_ == 0u);
                                                                    }
                                                                    let _e1818_ = phi_5441_;
                                                                    phi_5447_ = bitcast<f32>(select(_e1811_, 0u, _e1818_));
                                                                }
                                                                let _e1822_ = phi_5447_;
                                                                phi_5448_ = _e1822_;
                                                            }
                                                            let _e1824_ = phi_5448_;
                                                            phi_5449_ = _e1824_;
                                                        }
                                                        let _e1834_ = phi_5449_;
                                                        let _e1837_ = (1f + (_e1806_ * (_e1806_ + _e1834_)));
                                                        let _e1840_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1837_)));
                                                        let _e1844_ = (_e1840_ + (_e1840_ * (1f - (_e1837_ * _e1840_))));
                                                        let _e1848_ = (_e1844_ + (_e1844_ * (1f - (_e1837_ * _e1844_))));
                                                        let _e1849_ = (_e1806_ * _e1848_);
                                                        let _e1850_ = (_e1806_ * _e1849_);
                                                        if _e294_ {
                                                            let _e1851_ = (_e1849_ + _e1849_);
                                                            let _e1852_ = (_e1850_ + _e1850_);
                                                            phi_5479_ = type_25_(((_e1848_ + _e1848_) - 1f), -(_e1851_), _e1851_, (1f - _e1852_), (_e1851_ * _e1033_), (_e1852_ * _e1033_));
                                                        } else {
                                                            phi_5479_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1861_ = phi_5479_;
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_5490_ = _e827_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5490_ = _e827_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5490_ = _e827_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5490_ = _e827_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1868_ = phi_5490_;
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_5501_ = _e834_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5501_ = _e834_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5501_ = _e834_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5501_ = _e834_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1875_ = phi_5501_;
                                                        if _e1234_ {
                                                        } else {
                                                            let _e1877_ = (_e1232_ & 127u);
                                                            if (_e1877_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1877_] = _e1861_.member;
                                                            let _e1882_ = (128u + _e1877_);
                                                            if (_e1882_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1882_] = _e1861_.member_1_;
                                                            let _e1886_ = (256u + _e1877_);
                                                            if (_e1886_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1886_] = _e1861_.member_2_;
                                                            let _e1890_ = (384u + _e1877_);
                                                            if (_e1890_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1890_] = _e1861_.member_3_;
                                                            let _e1894_ = (512u + _e1877_);
                                                            if (_e1894_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1894_] = _e1861_.member_4_;
                                                            let _e1898_ = (640u + _e1877_);
                                                            if (_e1898_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1898_] = _e1861_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        if _e1234_ {
                                                            let _e1901_ = (_e1232_ & 127u);
                                                            if (_e1901_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e1904_ = scan_scratch[_e1901_];
                                                            let _e1905_ = (128u + _e1901_);
                                                            if (_e1905_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e1908_ = scan_scratch[_e1905_];
                                                            let _e1909_ = (256u + _e1901_);
                                                            if (_e1909_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e1912_ = scan_scratch[_e1909_];
                                                            let _e1913_ = (384u + _e1901_);
                                                            if (_e1913_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e1916_ = scan_scratch[_e1913_];
                                                            let _e1917_ = (512u + _e1901_);
                                                            if (_e1917_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e1920_ = scan_scratch[_e1917_];
                                                            let _e1921_ = (640u + _e1901_);
                                                            if (_e1921_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e1924_ = scan_scratch[_e1921_];
                                                            phi_5647_ = type_25_(((_e1861_.member * _e1904_) + (_e1861_.member_1_ * _e1912_)), ((_e1861_.member * _e1908_) + (_e1861_.member_1_ * _e1916_)), ((_e1861_.member_2_ * _e1904_) + (_e1861_.member_3_ * _e1912_)), ((_e1861_.member_2_ * _e1908_) + (_e1861_.member_3_ * _e1916_)), (((_e1861_.member * _e1920_) + (_e1861_.member_1_ * _e1924_)) + _e1861_.member_4_), (((_e1861_.member_2_ * _e1920_) + (_e1861_.member_3_ * _e1924_)) + _e1861_.member_5_));
                                                            phi_5648_ = type_25_(_e1904_, _e1908_, _e1912_, _e1916_, _e1920_, _e1924_);
                                                        } else {
                                                            phi_5647_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            phi_5648_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1954_ = phi_5647_;
                                                        let _e1956_ = phi_5648_;
                                                        workgroupBarrier();
                                                        if _e1234_ {
                                                            let _e1957_ = (_e1232_ & 127u);
                                                            if (_e1957_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1957_] = _e1954_.member;
                                                            let _e1962_ = (128u + _e1957_);
                                                            if (_e1962_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1962_] = _e1954_.member_1_;
                                                            let _e1966_ = (256u + _e1957_);
                                                            if (_e1966_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1966_] = _e1954_.member_2_;
                                                            let _e1970_ = (384u + _e1957_);
                                                            if (_e1970_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1970_] = _e1954_.member_3_;
                                                            let _e1974_ = (512u + _e1957_);
                                                            if (_e1974_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1974_] = _e1954_.member_4_;
                                                            let _e1978_ = (640u + _e1957_);
                                                            if (_e1978_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1978_] = _e1954_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        if _e1339_ {
                                                            let _e1981_ = (_e1230_ & 127u);
                                                            if (_e1981_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e1984_ = scan_scratch[_e1981_];
                                                            let _e1985_ = (128u + _e1981_);
                                                            if (_e1985_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e1988_ = scan_scratch[_e1985_];
                                                            let _e1989_ = (256u + _e1981_);
                                                            if (_e1989_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e1992_ = scan_scratch[_e1989_];
                                                            let _e1993_ = (384u + _e1981_);
                                                            if (_e1993_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e1996_ = scan_scratch[_e1993_];
                                                            let _e1997_ = (512u + _e1981_);
                                                            if (_e1997_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e2000_ = scan_scratch[_e1997_];
                                                            let _e2001_ = (640u + _e1981_);
                                                            if (_e2001_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e2004_ = scan_scratch[_e2001_];
                                                            phi_5754_ = type_25_(_e1984_, _e1988_, _e1992_, _e1996_, _e2000_, _e2004_);
                                                        } else {
                                                            phi_5754_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e2007_ = phi_5754_;
                                                        phi_5756_ = 1u;
                                                        phi_5759_ = _e2007_;
                                                        loop {
                                                            let _e2009_ = phi_5756_;
                                                            let _e2011_ = phi_5759_;
                                                            let _e2012_ = (_e2009_ < 128u);
                                                            if _e2012_ {
                                                                if _e1339_ {
                                                                    let _e2013_ = (_e1230_ >= _e2009_);
                                                                    if _e2013_ {
                                                                        let _e2015_ = ((_e1230_ - _e2009_) & 127u);
                                                                        if (_e2015_ < 1024u) {
                                                                        } else {
                                                                            phi_19695_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2018_ = scan_scratch[_e2015_];
                                                                        let _e2019_ = (128u + _e2015_);
                                                                        if (_e2019_ < 1024u) {
                                                                        } else {
                                                                            phi_19695_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2022_ = scan_scratch[_e2019_];
                                                                        let _e2023_ = (256u + _e2015_);
                                                                        if (_e2023_ < 1024u) {
                                                                        } else {
                                                                            phi_19695_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2026_ = scan_scratch[_e2023_];
                                                                        let _e2027_ = (384u + _e2015_);
                                                                        if (_e2027_ < 1024u) {
                                                                        } else {
                                                                            phi_19695_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2030_ = scan_scratch[_e2027_];
                                                                        let _e2031_ = (512u + _e2015_);
                                                                        if (_e2031_ < 1024u) {
                                                                        } else {
                                                                            phi_19695_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2034_ = scan_scratch[_e2031_];
                                                                        let _e2035_ = (640u + _e2015_);
                                                                        if (_e2035_ < 1024u) {
                                                                        } else {
                                                                            phi_19695_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2038_ = scan_scratch[_e2035_];
                                                                        phi_5859_ = type_25_(((_e2011_.member * _e2018_) + (_e2011_.member_1_ * _e2026_)), ((_e2011_.member * _e2022_) + (_e2011_.member_1_ * _e2030_)), ((_e2011_.member_2_ * _e2018_) + (_e2011_.member_3_ * _e2026_)), ((_e2011_.member_2_ * _e2022_) + (_e2011_.member_3_ * _e2030_)), (((_e2011_.member * _e2034_) + (_e2011_.member_1_ * _e2038_)) + _e2011_.member_4_), (((_e2011_.member_2_ * _e2034_) + (_e2011_.member_3_ * _e2038_)) + _e2011_.member_5_));
                                                                    } else {
                                                                        phi_5859_ = type_25_();
                                                                    }
                                                                    let _e2067_ = phi_5859_;
                                                                    phi_5861_ = _e2067_;
                                                                    phi_5862_ = select(true, false, _e2013_);
                                                                } else {
                                                                    phi_5861_ = type_25_();
                                                                    phi_5862_ = true;
                                                                }
                                                                let _e2070_ = phi_5861_;
                                                                let _e2072_ = phi_5862_;
                                                                if _e2072_ {
                                                                    phi_5866_ = _e2011_;
                                                                } else {
                                                                    phi_5866_ = _e2070_;
                                                                }
                                                                let _e2074_ = phi_5866_;
                                                                workgroupBarrier();
                                                                if _e1339_ {
                                                                    let _e2075_ = (_e1230_ & 127u);
                                                                    if (_e2075_ < 1024u) {
                                                                    } else {
                                                                        phi_19695_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2075_] = _e2074_.member;
                                                                    let _e2080_ = (128u + _e2075_);
                                                                    if (_e2080_ < 1024u) {
                                                                    } else {
                                                                        phi_19695_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2080_] = _e2074_.member_1_;
                                                                    let _e2084_ = (256u + _e2075_);
                                                                    if (_e2084_ < 1024u) {
                                                                    } else {
                                                                        phi_19695_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2084_] = _e2074_.member_2_;
                                                                    let _e2088_ = (384u + _e2075_);
                                                                    if (_e2088_ < 1024u) {
                                                                    } else {
                                                                        phi_19695_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2088_] = _e2074_.member_3_;
                                                                    let _e2092_ = (512u + _e2075_);
                                                                    if (_e2092_ < 1024u) {
                                                                    } else {
                                                                        phi_19695_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2092_] = _e2074_.member_4_;
                                                                    let _e2096_ = (640u + _e2075_);
                                                                    if (_e2096_ < 1024u) {
                                                                    } else {
                                                                        phi_19695_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2096_] = _e2074_.member_5_;
                                                                    phi_5919_ = _e2074_;
                                                                } else {
                                                                    phi_5919_ = _e2011_;
                                                                }
                                                                let _e2100_ = phi_5919_;
                                                                workgroupBarrier();
                                                                phi_5757_ = (_e2009_ << bitcast<u32>(1i));
                                                                phi_5760_ = _e2100_;
                                                            } else {
                                                                phi_5757_ = u32();
                                                                phi_5760_ = type_25_();
                                                            }
                                                            let _e2104_ = phi_5757_;
                                                            let _e2106_ = phi_5760_;
                                                            phi_5756_ = _e2104_;
                                                            phi_5759_ = _e2106_;
                                                            phi_19695_ = _e1468_;
                                                            if !(_e2012_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e2109_ = phi_19695_;
                                                        phi_19849_ = _e2109_;
                                                        if _e2109_ {
                                                            break;
                                                        }
                                                        if _e1469_ {
                                                            phi_5983_ = array<f32, 2>(_e1868_, _e1875_);
                                                        } else {
                                                            let _e2111_ = ((_e1232_ - 1u) & 127u);
                                                            if (_e2111_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e2114_ = scan_scratch[_e2111_];
                                                            let _e2115_ = (128u + _e2111_);
                                                            if (_e2115_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e2118_ = scan_scratch[_e2115_];
                                                            let _e2119_ = (256u + _e2111_);
                                                            if (_e2119_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e2122_ = scan_scratch[_e2119_];
                                                            let _e2123_ = (384u + _e2111_);
                                                            if (_e2123_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e2126_ = scan_scratch[_e2123_];
                                                            let _e2127_ = (512u + _e2111_);
                                                            if (_e2127_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e2130_ = scan_scratch[_e2127_];
                                                            let _e2131_ = (640u + _e2111_);
                                                            if (_e2131_ < 1024u) {
                                                            } else {
                                                                phi_19849_ = true;
                                                                break;
                                                            }
                                                            let _e2134_ = scan_scratch[_e2131_];
                                                            phi_5983_ = array<f32, 2>((((_e2114_ * _e1868_) + (_e2118_ * _e1875_)) + _e2130_), (((_e2122_ * _e1868_) + (_e2126_ * _e1875_)) + _e2134_));
                                                        }
                                                        let _e2145_ = phi_5983_;
                                                        if _e1234_ {
                                                            phi_6006_ = array<f32, 2>((((_e1956_.member * _e2145_[0]) + (_e1956_.member_1_ * _e2145_[1])) + _e1956_.member_4_), (((_e1956_.member_2_ * _e2145_[0]) + (_e1956_.member_3_ * _e2145_[1])) + _e1956_.member_5_));
                                                        } else {
                                                            phi_6006_ = _e2145_;
                                                        }
                                                        let _e2164_ = phi_6006_;
                                                        workgroupBarrier();
                                                        if _e1525_ {
                                                            phi_6065_ = 0u;
                                                        } else {
                                                            if (_e300_ <= 256u) {
                                                                phi_6064_ = (_e300_ - 1u);
                                                            } else {
                                                                phi_6064_ = 255u;
                                                            }
                                                            let _e2168_ = phi_6064_;
                                                            phi_6065_ = _e2168_;
                                                        }
                                                        let _e2170_ = phi_6065_;
                                                        if _e1525_ {
                                                            if (_e1230_ == 0u) {
                                                                scan_scratch[0] = _e1868_;
                                                                scan_scratch[1] = _e1875_;
                                                            }
                                                        } else {
                                                            if (_e1230_ == _e2170_) {
                                                                let _e2188_ = bitcast<u32>((((_e1861_.member * _e2164_[0]) + (_e1861_.member_1_ * _e2164_[1])) + _e1861_.member_4_));
                                                                let _e2189_ = (_e2188_ & 2139095040u);
                                                                if (_e2189_ == 2139095040u) {
                                                                    phi_6108_ = true;
                                                                } else {
                                                                    phi_6108_ = (_e2189_ == 0u);
                                                                }
                                                                let _e2193_ = phi_6108_;
                                                                scan_scratch[0] = bitcast<f32>(select(_e2188_, 0u, _e2193_));
                                                                let _e2197_ = bitcast<u32>((((_e1861_.member_2_ * _e2164_[0]) + (_e1861_.member_3_ * _e2164_[1])) + _e1861_.member_5_));
                                                                let _e2198_ = (_e2197_ & 2139095040u);
                                                                if (_e2198_ == 2139095040u) {
                                                                    phi_6125_ = true;
                                                                } else {
                                                                    phi_6125_ = (_e2198_ == 0u);
                                                                }
                                                                let _e2202_ = phi_6125_;
                                                                scan_scratch[1] = bitcast<f32>(select(_e2197_, 0u, _e2202_));
                                                            }
                                                        }
                                                        workgroupBarrier();
                                                        workgroupBarrier();
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_6147_ = vec4<f32>(_e2164_[0], _e848_.y, _e848_.z, _e848_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6147_ = vec4<f32>(_e848_.x, _e2164_[0], _e848_.z, _e848_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6147_ = vec4<f32>(_e848_.x, _e848_.y, _e2164_[0], _e848_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6147_ = vec4<f32>(_e848_.x, _e848_.y, _e848_.z, _e2164_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e2232_ = phi_6147_;
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_6159_ = vec4<f32>(_e2164_[1], _e846_.y, _e846_.z, _e846_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6159_ = vec4<f32>(_e846_.x, _e2164_[1], _e846_.z, _e846_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6159_ = vec4<f32>(_e846_.x, _e846_.y, _e2164_[1], _e846_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6159_ = vec4<f32>(_e846_.x, _e846_.y, _e846_.z, _e2164_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e2256_ = phi_6159_;
                                                        if _e294_ {
                                                            let _e2257_ = (_e1033_ - _e2164_[1]);
                                                            let _e2261_ = bitcast<u32>(((_e1848_ * _e2164_[0]) + (_e1849_ * _e2257_)));
                                                            let _e2262_ = (_e2261_ & 2139095040u);
                                                            if (_e2262_ == 2139095040u) {
                                                                phi_6179_ = true;
                                                            } else {
                                                                phi_6179_ = (_e2262_ == 0u);
                                                            }
                                                            let _e2266_ = phi_6179_;
                                                            let _e2268_ = bitcast<f32>(select(_e2261_, 0u, _e2266_));
                                                            switch bitcast<i32>(_e856_) {
                                                                case 0: {
                                                                    phi_6195_ = vec4<f32>(_e2268_, _e838_.y, _e838_.z, _e838_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6195_ = vec4<f32>(_e838_.x, _e2268_, _e838_.z, _e838_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6195_ = vec4<f32>(_e838_.x, _e838_.y, _e2268_, _e838_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6195_ = vec4<f32>(_e838_.x, _e838_.y, _e838_.z, _e2268_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2291_ = phi_6195_;
                                                            let _e2296_ = bitcast<u32>(((_e2164_[1] + (_e1849_ * _e2164_[0])) + (_e1850_ * _e2257_)));
                                                            let _e2297_ = (_e2296_ & 2139095040u);
                                                            if (_e2297_ == 2139095040u) {
                                                                phi_6212_ = true;
                                                            } else {
                                                                phi_6212_ = (_e2297_ == 0u);
                                                            }
                                                            let _e2301_ = phi_6212_;
                                                            let _e2303_ = bitcast<f32>(select(_e2296_, 0u, _e2301_));
                                                            switch bitcast<i32>(_e856_) {
                                                                case 0: {
                                                                    phi_6228_ = vec4<f32>(_e2303_, _e840_.y, _e840_.z, _e840_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6228_ = vec4<f32>(_e840_.x, _e2303_, _e840_.z, _e840_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6228_ = vec4<f32>(_e840_.x, _e840_.y, _e2303_, _e840_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6228_ = vec4<f32>(_e840_.x, _e840_.y, _e840_.z, _e2303_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2326_ = phi_6228_;
                                                            phi_6229_ = _e2291_;
                                                            phi_6230_ = _e2326_;
                                                        } else {
                                                            phi_6229_ = _e838_;
                                                            phi_6230_ = _e840_;
                                                        }
                                                        let _e2328_ = phi_6229_;
                                                        let _e2330_ = phi_6230_;
                                                        phi_19818_ = _e2109_;
                                                        phi_6231_ = _e2328_;
                                                        phi_6232_ = _e2330_;
                                                        phi_6233_ = _e2256_;
                                                        phi_6234_ = _e2232_;
                                                    }
                                                    let _e2332_ = phi_19818_;
                                                    let _e2334_ = phi_6231_;
                                                    let _e2336_ = phi_6232_;
                                                    let _e2338_ = phi_6233_;
                                                    let _e2340_ = phi_6234_;
                                                    phi_19817_ = _e2332_;
                                                    phi_6235_ = _e2334_;
                                                    phi_6236_ = _e2336_;
                                                    phi_6237_ = _e1689_;
                                                    phi_6238_ = _e1691_;
                                                    phi_6239_ = _e2338_;
                                                    phi_6240_ = _e2340_;
                                                    phi_6241_ = _e1617_;
                                                    phi_6242_ = _e1593_;
                                                }
                                                let _e2342_ = phi_19817_;
                                                let _e2344_ = phi_6235_;
                                                let _e2346_ = phi_6236_;
                                                let _e2348_ = phi_6237_;
                                                let _e2350_ = phi_6238_;
                                                let _e2352_ = phi_6239_;
                                                let _e2354_ = phi_6240_;
                                                let _e2356_ = phi_6241_;
                                                let _e2358_ = phi_6242_;
                                                phi_19816_ = _e2342_;
                                                phi_6243_ = _e2344_;
                                                phi_6244_ = _e2346_;
                                                phi_6245_ = _e2348_;
                                                phi_6246_ = _e2350_;
                                                phi_6247_ = _e2352_;
                                                phi_6248_ = _e2354_;
                                                phi_6249_ = _e2356_;
                                                phi_6250_ = _e2358_;
                                                phi_6251_ = _e1044_;
                                            } else {
                                                phi_19816_ = _e836_;
                                                phi_6243_ = vec4<f32>();
                                                phi_6244_ = vec4<f32>();
                                                phi_6245_ = vec4<f32>();
                                                phi_6246_ = vec4<f32>();
                                                phi_6247_ = vec4<f32>();
                                                phi_6248_ = vec4<f32>();
                                                phi_6249_ = vec4<f32>();
                                                phi_6250_ = vec4<f32>();
                                                phi_6251_ = true;
                                            }
                                            let _e2360_ = phi_19816_;
                                            let _e2362_ = phi_6243_;
                                            let _e2364_ = phi_6244_;
                                            let _e2366_ = phi_6245_;
                                            let _e2368_ = phi_6246_;
                                            let _e2370_ = phi_6247_;
                                            let _e2372_ = phi_6248_;
                                            let _e2374_ = phi_6249_;
                                            let _e2376_ = phi_6250_;
                                            let _e2378_ = phi_6251_;
                                            if _e2378_ {
                                                let _e2381_ = (1f + (_e887_ * (_e887_ + _e918_)));
                                                let _e2384_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2381_)));
                                                let _e2388_ = (_e2384_ + (_e2384_ * (1f - (_e2381_ * _e2384_))));
                                                let _e2392_ = (_e2388_ + (_e2388_ * (1f - (_e2381_ * _e2388_))));
                                                let _e2393_ = (_e887_ * _e2392_);
                                                let _e2394_ = (_e887_ * _e2393_);
                                                if _e137_ {
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_6284_ = _e813_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6284_ = _e813_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6284_ = _e813_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6284_ = _e813_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2867_ = phi_6284_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_6295_ = _e820_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6295_ = _e820_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6295_ = _e820_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6295_ = _e820_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2874_ = phi_6295_;
                                                    let _e2876_ = (_e111_ & 255u);
                                                    let _e2877_ = (_e2393_ + _e2393_);
                                                    let _e2878_ = (_e2394_ + _e2394_);
                                                    let _e2880_ = ((_e2392_ + _e2392_) - 1f);
                                                    let _e2881_ = -(_e2877_);
                                                    let _e2882_ = (1f - _e2878_);
                                                    if _e294_ {
                                                        phi_6308_ = (_e2877_ * _e1020_);
                                                    } else {
                                                        phi_6308_ = 0f;
                                                    }
                                                    let _e2885_ = phi_6308_;
                                                    if _e294_ {
                                                        phi_6313_ = (_e2878_ * _e1020_);
                                                    } else {
                                                        phi_6313_ = 0f;
                                                    }
                                                    let _e2888_ = phi_6313_;
                                                    let _e2889_ = (_e2876_ == 0u);
                                                    if _e2889_ {
                                                        if (_e300_ > 0u) {
                                                            phi_6330_ = (_e2888_ + ((_e2877_ * _e2867_) + (_e2882_ * _e2874_)));
                                                            phi_6331_ = (_e2885_ + ((_e2880_ * _e2867_) + (_e2881_ * _e2874_)));
                                                        } else {
                                                            phi_6330_ = _e2888_;
                                                            phi_6331_ = _e2885_;
                                                        }
                                                        let _e2900_ = phi_6330_;
                                                        let _e2902_ = phi_6331_;
                                                        phi_6332_ = _e2900_;
                                                        phi_6333_ = _e2902_;
                                                    } else {
                                                        phi_6332_ = _e2888_;
                                                        phi_6333_ = _e2885_;
                                                    }
                                                    let _e2904_ = phi_6332_;
                                                    let _e2906_ = phi_6333_;
                                                    let _e2907_ = (_e2876_ < 1024u);
                                                    if _e2907_ {
                                                    } else {
                                                        phi_19849_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2876_] = _e2906_;
                                                    let _e2909_ = (256u + _e2876_);
                                                    let _e2910_ = (_e2909_ < 1024u);
                                                    if _e2910_ {
                                                    } else {
                                                        phi_19849_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2909_] = _e2904_;
                                                    workgroupBarrier();
                                                    phi_6348_ = _e2882_;
                                                    phi_6351_ = _e2877_;
                                                    phi_6353_ = _e2881_;
                                                    phi_6355_ = _e2880_;
                                                    phi_6357_ = 1u;
                                                    phi_6359_ = _e2904_;
                                                    phi_6361_ = _e2906_;
                                                    loop {
                                                        let _e2913_ = phi_6348_;
                                                        let _e2915_ = phi_6351_;
                                                        let _e2917_ = phi_6353_;
                                                        let _e2919_ = phi_6355_;
                                                        let _e2921_ = phi_6357_;
                                                        let _e2923_ = phi_6359_;
                                                        let _e2925_ = phi_6361_;
                                                        let _e2926_ = (_e2921_ < 256u);
                                                        if _e2926_ {
                                                            if (_e2876_ >= _e2921_) {
                                                                let _e2929_ = ((_e2876_ - _e2921_) & 255u);
                                                                if (_e2929_ < 1024u) {
                                                                } else {
                                                                    phi_19839_ = true;
                                                                    break;
                                                                }
                                                                let _e2932_ = scan_scratch[_e2929_];
                                                                let _e2933_ = (256u + _e2929_);
                                                                if (_e2933_ < 1024u) {
                                                                } else {
                                                                    phi_19839_ = true;
                                                                    break;
                                                                }
                                                                let _e2936_ = scan_scratch[_e2933_];
                                                                phi_6398_ = (((_e2915_ * _e2932_) + (_e2913_ * _e2936_)) + _e2923_);
                                                                phi_6399_ = (((_e2919_ * _e2932_) + (_e2917_ * _e2936_)) + _e2925_);
                                                            } else {
                                                                phi_6398_ = _e2923_;
                                                                phi_6399_ = _e2925_;
                                                            }
                                                            let _e2946_ = phi_6398_;
                                                            let _e2948_ = phi_6399_;
                                                            workgroupBarrier();
                                                            if _e2907_ {
                                                            } else {
                                                                phi_19839_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2876_] = _e2948_;
                                                            if _e2910_ {
                                                            } else {
                                                                phi_19839_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2909_] = _e2946_;
                                                            let _e2952_ = (_e2919_ + _e2913_);
                                                            workgroupBarrier();
                                                            phi_6349_ = ((_e2915_ * _e2917_) + (_e2913_ * _e2913_));
                                                            phi_6352_ = (_e2915_ * _e2952_);
                                                            phi_6354_ = (_e2917_ * _e2952_);
                                                            phi_6356_ = ((_e2919_ * _e2919_) + (_e2917_ * _e2915_));
                                                            phi_6358_ = (_e2921_ << bitcast<u32>(1i));
                                                            phi_6360_ = _e2946_;
                                                            phi_6362_ = _e2948_;
                                                        } else {
                                                            phi_6349_ = f32();
                                                            phi_6352_ = f32();
                                                            phi_6354_ = f32();
                                                            phi_6356_ = f32();
                                                            phi_6358_ = u32();
                                                            phi_6360_ = f32();
                                                            phi_6362_ = f32();
                                                        }
                                                        let _e2961_ = phi_6349_;
                                                        let _e2963_ = phi_6352_;
                                                        let _e2965_ = phi_6354_;
                                                        let _e2967_ = phi_6356_;
                                                        let _e2969_ = phi_6358_;
                                                        let _e2971_ = phi_6360_;
                                                        let _e2973_ = phi_6362_;
                                                        phi_6348_ = _e2961_;
                                                        phi_6351_ = _e2963_;
                                                        phi_6353_ = _e2965_;
                                                        phi_6355_ = _e2967_;
                                                        phi_6357_ = _e2969_;
                                                        phi_6359_ = _e2971_;
                                                        phi_6361_ = _e2973_;
                                                        phi_19839_ = _e2360_;
                                                        if !(_e2926_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2976_ = phi_19839_;
                                                    phi_19849_ = _e2976_;
                                                    if _e2976_ {
                                                        break;
                                                    }
                                                    if _e2889_ {
                                                        phi_6448_ = array<f32, 2>(_e2867_, _e2874_);
                                                    } else {
                                                        let _e2978_ = ((_e2876_ - 1u) & 255u);
                                                        if (_e2978_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e2981_ = scan_scratch[_e2978_];
                                                        let _e2982_ = (256u + _e2978_);
                                                        if (_e2982_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e2985_ = scan_scratch[_e2982_];
                                                        phi_6448_ = array<f32, 2>(_e2981_, _e2985_);
                                                    }
                                                    let _e2988_ = phi_6448_;
                                                    if (_e300_ > 0u) {
                                                        if (_e300_ <= 256u) {
                                                            phi_6458_ = (_e300_ - 1u);
                                                        } else {
                                                            phi_6458_ = 255u;
                                                        }
                                                        let _e2993_ = phi_6458_;
                                                        if (_e2993_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        if ((256u + _e2993_) < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_6505_ = vec4<f32>(_e2988_[0], _e852_.y, _e852_.z, _e852_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6505_ = vec4<f32>(_e852_.x, _e2988_[0], _e852_.z, _e852_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6505_ = vec4<f32>(_e852_.x, _e852_.y, _e2988_[0], _e852_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6505_ = vec4<f32>(_e852_.x, _e852_.y, _e852_.z, _e2988_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e3020_ = phi_6505_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_6517_ = vec4<f32>(_e2988_[1], _e850_.y, _e850_.z, _e850_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6517_ = vec4<f32>(_e850_.x, _e2988_[1], _e850_.z, _e850_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6517_ = vec4<f32>(_e850_.x, _e850_.y, _e2988_[1], _e850_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6517_ = vec4<f32>(_e850_.x, _e850_.y, _e850_.z, _e2988_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e3044_ = phi_6517_;
                                                    if _e294_ {
                                                        let _e3045_ = (_e1020_ - _e2988_[1]);
                                                        let _e3049_ = bitcast<u32>(((_e2392_ * _e2988_[0]) + (_e2393_ * _e3045_)));
                                                        let _e3050_ = (_e3049_ & 2139095040u);
                                                        if (_e3050_ == 2139095040u) {
                                                            phi_6537_ = true;
                                                        } else {
                                                            phi_6537_ = (_e3050_ == 0u);
                                                        }
                                                        let _e3054_ = phi_6537_;
                                                        let _e3056_ = bitcast<f32>(select(_e3049_, 0u, _e3054_));
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_6553_ = vec4<f32>(_e3056_, _e842_.y, _e842_.z, _e842_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6553_ = vec4<f32>(_e842_.x, _e3056_, _e842_.z, _e842_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6553_ = vec4<f32>(_e842_.x, _e842_.y, _e3056_, _e842_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6553_ = vec4<f32>(_e842_.x, _e842_.y, _e842_.z, _e3056_);
                                                                break;
                                                            }
                                                        }
                                                        let _e3079_ = phi_6553_;
                                                        let _e3084_ = bitcast<u32>(((_e2988_[1] + (_e2393_ * _e2988_[0])) + (_e2394_ * _e3045_)));
                                                        let _e3085_ = (_e3084_ & 2139095040u);
                                                        if (_e3085_ == 2139095040u) {
                                                            phi_6570_ = true;
                                                        } else {
                                                            phi_6570_ = (_e3085_ == 0u);
                                                        }
                                                        let _e3089_ = phi_6570_;
                                                        let _e3091_ = bitcast<f32>(select(_e3084_, 0u, _e3089_));
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_6586_ = vec4<f32>(_e3091_, _e844_.y, _e844_.z, _e844_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6586_ = vec4<f32>(_e844_.x, _e3091_, _e844_.z, _e844_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6586_ = vec4<f32>(_e844_.x, _e844_.y, _e3091_, _e844_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6586_ = vec4<f32>(_e844_.x, _e844_.y, _e844_.z, _e3091_);
                                                                break;
                                                            }
                                                        }
                                                        let _e3114_ = phi_6586_;
                                                        phi_6587_ = _e3079_;
                                                        phi_6588_ = _e3114_;
                                                    } else {
                                                        phi_6587_ = _e842_;
                                                        phi_6588_ = _e844_;
                                                    }
                                                    let _e3116_ = phi_6587_;
                                                    let _e3118_ = phi_6588_;
                                                    phi_19852_ = _e2976_;
                                                    phi_7153_ = _e838_;
                                                    phi_7154_ = _e840_;
                                                    phi_7155_ = _e3116_;
                                                    phi_7156_ = _e3118_;
                                                    phi_7157_ = _e846_;
                                                    phi_7158_ = _e848_;
                                                    phi_7159_ = _e3044_;
                                                    phi_7160_ = _e3020_;
                                                } else {
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_6599_ = _e813_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6599_ = _e813_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6599_ = _e813_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6599_ = _e813_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2401_ = phi_6599_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_6610_ = _e820_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6610_ = _e820_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6610_ = _e820_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6610_ = _e820_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2408_ = phi_6610_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_6622_ = _e827_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6622_ = _e827_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6622_ = _e827_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6622_ = _e827_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2416_ = phi_6622_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_6633_ = _e834_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6633_ = _e834_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6633_ = _e834_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6633_ = _e834_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2423_ = phi_6633_;
                                                    let _e2425_ = (_e111_ & 255u);
                                                    let _e2426_ = (_e2393_ + _e2393_);
                                                    let _e2427_ = (_e2394_ + _e2394_);
                                                    let _e2429_ = ((_e2392_ + _e2392_) - 1f);
                                                    let _e2430_ = -(_e2426_);
                                                    let _e2431_ = (1f - _e2427_);
                                                    if _e294_ {
                                                        phi_6646_ = (_e2426_ * _e1020_);
                                                    } else {
                                                        phi_6646_ = 0f;
                                                    }
                                                    let _e2434_ = phi_6646_;
                                                    if _e294_ {
                                                        phi_6651_ = (_e2427_ * _e1020_);
                                                    } else {
                                                        phi_6651_ = 0f;
                                                    }
                                                    let _e2437_ = phi_6651_;
                                                    if _e294_ {
                                                        phi_6656_ = (_e2426_ * _e1033_);
                                                    } else {
                                                        phi_6656_ = 0f;
                                                    }
                                                    let _e2440_ = phi_6656_;
                                                    if _e294_ {
                                                        phi_6661_ = (_e2427_ * _e1033_);
                                                    } else {
                                                        phi_6661_ = 0f;
                                                    }
                                                    let _e2443_ = phi_6661_;
                                                    let _e2444_ = (_e2425_ == 0u);
                                                    if _e2444_ {
                                                        if (_e300_ > 0u) {
                                                            phi_6686_ = (_e2443_ + ((_e2426_ * _e2416_) + (_e2431_ * _e2423_)));
                                                            phi_6687_ = (_e2440_ + ((_e2429_ * _e2416_) + (_e2430_ * _e2423_)));
                                                            phi_6688_ = (_e2437_ + ((_e2426_ * _e2401_) + (_e2431_ * _e2408_)));
                                                            phi_6689_ = (_e2434_ + ((_e2429_ * _e2401_) + (_e2430_ * _e2408_)));
                                                        } else {
                                                            phi_6686_ = _e2443_;
                                                            phi_6687_ = _e2440_;
                                                            phi_6688_ = _e2437_;
                                                            phi_6689_ = _e2434_;
                                                        }
                                                        let _e2463_ = phi_6686_;
                                                        let _e2465_ = phi_6687_;
                                                        let _e2467_ = phi_6688_;
                                                        let _e2469_ = phi_6689_;
                                                        phi_6690_ = _e2463_;
                                                        phi_6691_ = _e2465_;
                                                        phi_6692_ = _e2467_;
                                                        phi_6693_ = _e2469_;
                                                    } else {
                                                        phi_6690_ = _e2443_;
                                                        phi_6691_ = _e2440_;
                                                        phi_6692_ = _e2437_;
                                                        phi_6693_ = _e2434_;
                                                    }
                                                    let _e2471_ = phi_6690_;
                                                    let _e2473_ = phi_6691_;
                                                    let _e2475_ = phi_6692_;
                                                    let _e2477_ = phi_6693_;
                                                    let _e2478_ = (_e2425_ < 1024u);
                                                    if _e2478_ {
                                                    } else {
                                                        phi_19849_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2425_] = _e2477_;
                                                    let _e2480_ = (256u + _e2425_);
                                                    let _e2481_ = (_e2480_ < 1024u);
                                                    if _e2481_ {
                                                    } else {
                                                        phi_19849_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2480_] = _e2475_;
                                                    let _e2483_ = (512u + _e2425_);
                                                    let _e2484_ = (_e2483_ < 1024u);
                                                    if _e2484_ {
                                                    } else {
                                                        phi_19849_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2483_] = _e2473_;
                                                    let _e2486_ = (768u + _e2425_);
                                                    let _e2487_ = (_e2486_ < 1024u);
                                                    if _e2487_ {
                                                    } else {
                                                        phi_19849_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2486_] = _e2471_;
                                                    workgroupBarrier();
                                                    phi_6722_ = _e2431_;
                                                    phi_6725_ = _e2426_;
                                                    phi_6727_ = _e2430_;
                                                    phi_6729_ = _e2429_;
                                                    phi_6731_ = 1u;
                                                    phi_6733_ = _e2471_;
                                                    phi_6735_ = _e2473_;
                                                    phi_6737_ = _e2475_;
                                                    phi_6739_ = _e2477_;
                                                    loop {
                                                        let _e2490_ = phi_6722_;
                                                        let _e2492_ = phi_6725_;
                                                        let _e2494_ = phi_6727_;
                                                        let _e2496_ = phi_6729_;
                                                        let _e2498_ = phi_6731_;
                                                        let _e2500_ = phi_6733_;
                                                        let _e2502_ = phi_6735_;
                                                        let _e2504_ = phi_6737_;
                                                        let _e2506_ = phi_6739_;
                                                        let _e2507_ = (_e2498_ < 256u);
                                                        if _e2507_ {
                                                            if (_e2425_ >= _e2498_) {
                                                                let _e2510_ = ((_e2425_ - _e2498_) & 255u);
                                                                if (_e2510_ < 1024u) {
                                                                } else {
                                                                    phi_19802_ = true;
                                                                    break;
                                                                }
                                                                let _e2513_ = scan_scratch[_e2510_];
                                                                let _e2514_ = (256u + _e2510_);
                                                                if (_e2514_ < 1024u) {
                                                                } else {
                                                                    phi_19802_ = true;
                                                                    break;
                                                                }
                                                                let _e2517_ = scan_scratch[_e2514_];
                                                                let _e2518_ = (512u + _e2510_);
                                                                if (_e2518_ < 1024u) {
                                                                } else {
                                                                    phi_19802_ = true;
                                                                    break;
                                                                }
                                                                let _e2521_ = scan_scratch[_e2518_];
                                                                let _e2522_ = (768u + _e2510_);
                                                                if (_e2522_ < 1024u) {
                                                                } else {
                                                                    phi_19802_ = true;
                                                                    break;
                                                                }
                                                                let _e2525_ = scan_scratch[_e2522_];
                                                                phi_6800_ = (((_e2492_ * _e2521_) + (_e2490_ * _e2525_)) + _e2500_);
                                                                phi_6801_ = (((_e2496_ * _e2521_) + (_e2494_ * _e2525_)) + _e2502_);
                                                                phi_6802_ = (((_e2492_ * _e2513_) + (_e2490_ * _e2517_)) + _e2504_);
                                                                phi_6803_ = (((_e2496_ * _e2513_) + (_e2494_ * _e2517_)) + _e2506_);
                                                            } else {
                                                                phi_6800_ = _e2500_;
                                                                phi_6801_ = _e2502_;
                                                                phi_6802_ = _e2504_;
                                                                phi_6803_ = _e2506_;
                                                            }
                                                            let _e2543_ = phi_6800_;
                                                            let _e2545_ = phi_6801_;
                                                            let _e2547_ = phi_6802_;
                                                            let _e2549_ = phi_6803_;
                                                            workgroupBarrier();
                                                            if _e2478_ {
                                                            } else {
                                                                phi_19802_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2425_] = _e2549_;
                                                            if _e2481_ {
                                                            } else {
                                                                phi_19802_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2480_] = _e2547_;
                                                            if _e2484_ {
                                                            } else {
                                                                phi_19802_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2483_] = _e2545_;
                                                            if _e2487_ {
                                                            } else {
                                                                phi_19802_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2486_] = _e2543_;
                                                            let _e2553_ = (_e2496_ + _e2490_);
                                                            workgroupBarrier();
                                                            phi_6723_ = ((_e2492_ * _e2494_) + (_e2490_ * _e2490_));
                                                            phi_6726_ = (_e2492_ * _e2553_);
                                                            phi_6728_ = (_e2494_ * _e2553_);
                                                            phi_6730_ = ((_e2496_ * _e2496_) + (_e2494_ * _e2492_));
                                                            phi_6732_ = (_e2498_ << bitcast<u32>(1i));
                                                            phi_6734_ = _e2543_;
                                                            phi_6736_ = _e2545_;
                                                            phi_6738_ = _e2547_;
                                                            phi_6740_ = _e2549_;
                                                        } else {
                                                            phi_6723_ = f32();
                                                            phi_6726_ = f32();
                                                            phi_6728_ = f32();
                                                            phi_6730_ = f32();
                                                            phi_6732_ = u32();
                                                            phi_6734_ = f32();
                                                            phi_6736_ = f32();
                                                            phi_6738_ = f32();
                                                            phi_6740_ = f32();
                                                        }
                                                        let _e2562_ = phi_6723_;
                                                        let _e2564_ = phi_6726_;
                                                        let _e2566_ = phi_6728_;
                                                        let _e2568_ = phi_6730_;
                                                        let _e2570_ = phi_6732_;
                                                        let _e2572_ = phi_6734_;
                                                        let _e2574_ = phi_6736_;
                                                        let _e2576_ = phi_6738_;
                                                        let _e2578_ = phi_6740_;
                                                        phi_6722_ = _e2562_;
                                                        phi_6725_ = _e2564_;
                                                        phi_6727_ = _e2566_;
                                                        phi_6729_ = _e2568_;
                                                        phi_6731_ = _e2570_;
                                                        phi_6733_ = _e2572_;
                                                        phi_6735_ = _e2574_;
                                                        phi_6737_ = _e2576_;
                                                        phi_6739_ = _e2578_;
                                                        phi_19802_ = _e2360_;
                                                        if !(_e2507_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2581_ = phi_19802_;
                                                    phi_19849_ = _e2581_;
                                                    if _e2581_ {
                                                        break;
                                                    }
                                                    if _e2444_ {
                                                        phi_6883_ = array<f32, 2>(_e2416_, _e2423_);
                                                        phi_6884_ = array<f32, 2>(_e2401_, _e2408_);
                                                    } else {
                                                        let _e2583_ = ((_e2425_ - 1u) & 255u);
                                                        if (_e2583_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e2586_ = scan_scratch[_e2583_];
                                                        let _e2587_ = (256u + _e2583_);
                                                        if (_e2587_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e2590_ = scan_scratch[_e2587_];
                                                        let _e2592_ = (512u + _e2583_);
                                                        if (_e2592_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e2595_ = scan_scratch[_e2592_];
                                                        let _e2596_ = (768u + _e2583_);
                                                        if (_e2596_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        let _e2599_ = scan_scratch[_e2596_];
                                                        phi_6883_ = array<f32, 2>(_e2595_, _e2599_);
                                                        phi_6884_ = array<f32, 2>(_e2586_, _e2590_);
                                                    }
                                                    let _e2602_ = phi_6883_;
                                                    let _e2604_ = phi_6884_;
                                                    if (_e300_ > 0u) {
                                                        if (_e300_ <= 256u) {
                                                            phi_6894_ = (_e300_ - 1u);
                                                        } else {
                                                            phi_6894_ = 255u;
                                                        }
                                                        let _e2609_ = phi_6894_;
                                                        if (_e2609_ < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        if ((256u + _e2609_) < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        if ((512u + _e2609_) < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                        if ((768u + _e2609_) < 1024u) {
                                                        } else {
                                                            phi_19849_ = true;
                                                            break;
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_6977_ = vec4<f32>(_e2604_[0], _e852_.y, _e852_.z, _e852_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6977_ = vec4<f32>(_e852_.x, _e2604_[0], _e852_.z, _e852_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6977_ = vec4<f32>(_e852_.x, _e852_.y, _e2604_[0], _e852_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6977_ = vec4<f32>(_e852_.x, _e852_.y, _e852_.z, _e2604_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2640_ = phi_6977_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_6989_ = vec4<f32>(_e2604_[1], _e850_.y, _e850_.z, _e850_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6989_ = vec4<f32>(_e850_.x, _e2604_[1], _e850_.z, _e850_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6989_ = vec4<f32>(_e850_.x, _e850_.y, _e2604_[1], _e850_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6989_ = vec4<f32>(_e850_.x, _e850_.y, _e850_.z, _e2604_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2664_ = phi_6989_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_7001_ = vec4<f32>(_e2602_[0], _e848_.y, _e848_.z, _e848_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_7001_ = vec4<f32>(_e848_.x, _e2602_[0], _e848_.z, _e848_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_7001_ = vec4<f32>(_e848_.x, _e848_.y, _e2602_[0], _e848_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_7001_ = vec4<f32>(_e848_.x, _e848_.y, _e848_.z, _e2602_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2688_ = phi_7001_;
                                                    switch bitcast<i32>(_e856_) {
                                                        case 0: {
                                                            phi_7013_ = vec4<f32>(_e2602_[1], _e846_.y, _e846_.z, _e846_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_7013_ = vec4<f32>(_e846_.x, _e2602_[1], _e846_.z, _e846_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_7013_ = vec4<f32>(_e846_.x, _e846_.y, _e2602_[1], _e846_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_7013_ = vec4<f32>(_e846_.x, _e846_.y, _e846_.z, _e2602_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2712_ = phi_7013_;
                                                    if _e294_ {
                                                        let _e2713_ = (_e1020_ - _e2604_[1]);
                                                        let _e2717_ = bitcast<u32>(((_e2392_ * _e2604_[0]) + (_e2393_ * _e2713_)));
                                                        let _e2718_ = (_e2717_ & 2139095040u);
                                                        if (_e2718_ == 2139095040u) {
                                                            phi_7033_ = true;
                                                        } else {
                                                            phi_7033_ = (_e2718_ == 0u);
                                                        }
                                                        let _e2722_ = phi_7033_;
                                                        let _e2724_ = bitcast<f32>(select(_e2717_, 0u, _e2722_));
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_7049_ = vec4<f32>(_e2724_, _e842_.y, _e842_.z, _e842_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_7049_ = vec4<f32>(_e842_.x, _e2724_, _e842_.z, _e842_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_7049_ = vec4<f32>(_e842_.x, _e842_.y, _e2724_, _e842_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_7049_ = vec4<f32>(_e842_.x, _e842_.y, _e842_.z, _e2724_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2747_ = phi_7049_;
                                                        let _e2752_ = bitcast<u32>(((_e2604_[1] + (_e2393_ * _e2604_[0])) + (_e2394_ * _e2713_)));
                                                        let _e2753_ = (_e2752_ & 2139095040u);
                                                        if (_e2753_ == 2139095040u) {
                                                            phi_7066_ = true;
                                                        } else {
                                                            phi_7066_ = (_e2753_ == 0u);
                                                        }
                                                        let _e2757_ = phi_7066_;
                                                        let _e2759_ = bitcast<f32>(select(_e2752_, 0u, _e2757_));
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_7082_ = vec4<f32>(_e2759_, _e844_.y, _e844_.z, _e844_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_7082_ = vec4<f32>(_e844_.x, _e2759_, _e844_.z, _e844_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_7082_ = vec4<f32>(_e844_.x, _e844_.y, _e2759_, _e844_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_7082_ = vec4<f32>(_e844_.x, _e844_.y, _e844_.z, _e2759_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2782_ = phi_7082_;
                                                        let _e2783_ = (_e1033_ - _e2602_[1]);
                                                        let _e2787_ = bitcast<u32>(((_e2392_ * _e2602_[0]) + (_e2393_ * _e2783_)));
                                                        let _e2788_ = (_e2787_ & 2139095040u);
                                                        if (_e2788_ == 2139095040u) {
                                                            phi_7099_ = true;
                                                        } else {
                                                            phi_7099_ = (_e2788_ == 0u);
                                                        }
                                                        let _e2792_ = phi_7099_;
                                                        let _e2794_ = bitcast<f32>(select(_e2787_, 0u, _e2792_));
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_7115_ = vec4<f32>(_e2794_, _e838_.y, _e838_.z, _e838_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_7115_ = vec4<f32>(_e838_.x, _e2794_, _e838_.z, _e838_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_7115_ = vec4<f32>(_e838_.x, _e838_.y, _e2794_, _e838_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_7115_ = vec4<f32>(_e838_.x, _e838_.y, _e838_.z, _e2794_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2817_ = phi_7115_;
                                                        let _e2822_ = bitcast<u32>(((_e2602_[1] + (_e2393_ * _e2602_[0])) + (_e2394_ * _e2783_)));
                                                        let _e2823_ = (_e2822_ & 2139095040u);
                                                        if (_e2823_ == 2139095040u) {
                                                            phi_7132_ = true;
                                                        } else {
                                                            phi_7132_ = (_e2823_ == 0u);
                                                        }
                                                        let _e2827_ = phi_7132_;
                                                        let _e2829_ = bitcast<f32>(select(_e2822_, 0u, _e2827_));
                                                        switch bitcast<i32>(_e856_) {
                                                            case 0: {
                                                                phi_7148_ = vec4<f32>(_e2829_, _e840_.y, _e840_.z, _e840_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_7148_ = vec4<f32>(_e840_.x, _e2829_, _e840_.z, _e840_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_7148_ = vec4<f32>(_e840_.x, _e840_.y, _e2829_, _e840_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_7148_ = vec4<f32>(_e840_.x, _e840_.y, _e840_.z, _e2829_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2852_ = phi_7148_;
                                                        phi_7149_ = _e2817_;
                                                        phi_7150_ = _e2852_;
                                                        phi_7151_ = _e2747_;
                                                        phi_7152_ = _e2782_;
                                                    } else {
                                                        phi_7149_ = _e838_;
                                                        phi_7150_ = _e840_;
                                                        phi_7151_ = _e842_;
                                                        phi_7152_ = _e844_;
                                                    }
                                                    let _e2854_ = phi_7149_;
                                                    let _e2856_ = phi_7150_;
                                                    let _e2858_ = phi_7151_;
                                                    let _e2860_ = phi_7152_;
                                                    phi_19852_ = _e2581_;
                                                    phi_7153_ = _e2854_;
                                                    phi_7154_ = _e2856_;
                                                    phi_7155_ = _e2858_;
                                                    phi_7156_ = _e2860_;
                                                    phi_7157_ = _e2712_;
                                                    phi_7158_ = _e2688_;
                                                    phi_7159_ = _e2664_;
                                                    phi_7160_ = _e2640_;
                                                }
                                                let _e3120_ = phi_19852_;
                                                let _e3122_ = phi_7153_;
                                                let _e3124_ = phi_7154_;
                                                let _e3126_ = phi_7155_;
                                                let _e3128_ = phi_7156_;
                                                let _e3130_ = phi_7157_;
                                                let _e3132_ = phi_7158_;
                                                let _e3134_ = phi_7159_;
                                                let _e3136_ = phi_7160_;
                                                phi_19851_ = _e3120_;
                                                phi_7161_ = _e3122_;
                                                phi_7162_ = _e3124_;
                                                phi_7163_ = _e3126_;
                                                phi_7164_ = _e3128_;
                                                phi_7165_ = _e3130_;
                                                phi_7166_ = _e3132_;
                                                phi_7167_ = _e3134_;
                                                phi_7168_ = _e3136_;
                                            } else {
                                                phi_19851_ = _e2360_;
                                                phi_7161_ = _e2362_;
                                                phi_7162_ = _e2364_;
                                                phi_7163_ = _e2366_;
                                                phi_7164_ = _e2368_;
                                                phi_7165_ = _e2370_;
                                                phi_7166_ = _e2372_;
                                                phi_7167_ = _e2374_;
                                                phi_7168_ = _e2376_;
                                            }
                                            let _e3138_ = phi_19851_;
                                            let _e3140_ = phi_7161_;
                                            let _e3142_ = phi_7162_;
                                            let _e3144_ = phi_7163_;
                                            let _e3146_ = phi_7164_;
                                            let _e3148_ = phi_7165_;
                                            let _e3150_ = phi_7166_;
                                            let _e3152_ = phi_7167_;
                                            let _e3154_ = phi_7168_;
                                            phi_19850_ = _e3138_;
                                            phi_2744_ = _e3140_;
                                            phi_2747_ = _e3142_;
                                            phi_2749_ = _e3144_;
                                            phi_2751_ = _e3146_;
                                            phi_2753_ = _e3148_;
                                            phi_2755_ = _e3150_;
                                            phi_2757_ = _e3152_;
                                            phi_2759_ = _e3154_;
                                            phi_2761_ = (_e854_ + 1u);
                                        } else {
                                            phi_19850_ = _e836_;
                                            phi_2744_ = vec4<f32>();
                                            phi_2747_ = vec4<f32>();
                                            phi_2749_ = vec4<f32>();
                                            phi_2751_ = vec4<f32>();
                                            phi_2753_ = vec4<f32>();
                                            phi_2755_ = vec4<f32>();
                                            phi_2757_ = vec4<f32>();
                                            phi_2759_ = vec4<f32>();
                                            phi_2761_ = u32();
                                        }
                                        let _e3157_ = phi_19850_;
                                        let _e3159_ = phi_2744_;
                                        let _e3161_ = phi_2747_;
                                        let _e3163_ = phi_2749_;
                                        let _e3165_ = phi_2751_;
                                        let _e3167_ = phi_2753_;
                                        let _e3169_ = phi_2755_;
                                        let _e3171_ = phi_2757_;
                                        let _e3173_ = phi_2759_;
                                        let _e3175_ = phi_2761_;
                                        phi_19470_ = _e3157_;
                                        phi_2743_ = _e3159_;
                                        phi_2746_ = _e3161_;
                                        phi_2748_ = _e3163_;
                                        phi_2750_ = _e3165_;
                                        phi_2752_ = _e3167_;
                                        phi_2754_ = _e3169_;
                                        phi_2756_ = _e3171_;
                                        phi_2758_ = _e3173_;
                                        phi_2760_ = _e3175_;
                                        phi_19849_ = _e3157_;
                                        if !(_e855_) {
                                            break;
                                        }
                                    }
                                    let _e3178_ = phi_19849_;
                                    if _e3178_ {
                                        break;
                                    }
                                    if _e294_ {
                                        if (_e288_ == 2u) {
                                            let _e4058_ = (_e302_ * select(6u, 3u, _e137_));
                                            let _e4059_ = (_e4058_ < _e103_);
                                            if _e4059_ {
                                                if _e4059_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4062_ = upstream_adjs.member[_e4058_];
                                                phi_7190_ = _e4062_;
                                            } else {
                                                phi_7190_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4064_ = phi_7190_;
                                            let _e4065_ = (_e4058_ + 1u);
                                            let _e4066_ = (_e4065_ < _e103_);
                                            if _e4066_ {
                                                if _e4066_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4069_ = upstream_adjs.member[_e4065_];
                                                phi_7203_ = _e4069_;
                                            } else {
                                                phi_7203_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4071_ = phi_7203_;
                                            let _e4072_ = (_e4058_ + 2u);
                                            let _e4073_ = (_e4072_ < _e103_);
                                            if _e4073_ {
                                                if _e4073_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4076_ = upstream_adjs.member[_e4072_];
                                                phi_7216_ = _e4076_;
                                            } else {
                                                phi_7216_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4078_ = phi_7216_;
                                            if _e137_ {
                                                phi_7259_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_7260_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_7261_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e4079_ = (_e4058_ + 3u);
                                                let _e4080_ = (_e4079_ < _e103_);
                                                if _e4080_ {
                                                    if _e4080_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4083_ = upstream_adjs.member[_e4079_];
                                                    phi_7232_ = _e4083_;
                                                } else {
                                                    phi_7232_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4085_ = phi_7232_;
                                                let _e4086_ = (_e4058_ + 4u);
                                                let _e4087_ = (_e4086_ < _e103_);
                                                if _e4087_ {
                                                    if _e4087_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4090_ = upstream_adjs.member[_e4086_];
                                                    phi_7245_ = _e4090_;
                                                } else {
                                                    phi_7245_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4092_ = phi_7245_;
                                                let _e4093_ = (_e4058_ + 5u);
                                                let _e4094_ = (_e4093_ < _e103_);
                                                if _e4094_ {
                                                    if _e4094_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4097_ = upstream_adjs.member[_e4093_];
                                                    phi_7258_ = _e4097_;
                                                } else {
                                                    phi_7258_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4099_ = phi_7258_;
                                                phi_7259_ = _e4092_;
                                                phi_7260_ = _e4085_;
                                                phi_7261_ = _e4099_;
                                            }
                                            let _e4101_ = phi_7259_;
                                            let _e4103_ = phi_7260_;
                                            let _e4105_ = phi_7261_;
                                            phi_8647_ = _e4101_;
                                            phi_8648_ = _e4103_;
                                            phi_8649_ = _e4071_;
                                            phi_8650_ = _e4064_;
                                            phi_8651_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8652_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8653_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8654_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8655_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8656_ = 0f;
                                            phi_8657_ = array<vec4<f32>, 4>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                            phi_8658_ = _e4105_;
                                            phi_8659_ = _e4078_;
                                        } else {
                                            let _e3180_ = (_e302_ * _e289_);
                                            let _e3181_ = (_e3180_ < _e103_);
                                            if _e3181_ {
                                                if _e3181_ {
                                                } else {
                                                    break;
                                                }
                                                let _e3184_ = upstream_adjs.member[_e3180_];
                                                phi_7274_ = _e3184_;
                                            } else {
                                                phi_7274_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e3186_ = phi_7274_;
                                            if _e137_ {
                                                phi_7291_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e3187_ = (_e3180_ + 1u);
                                                let _e3188_ = (_e3187_ < _e103_);
                                                if _e3188_ {
                                                    if _e3188_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e3191_ = upstream_adjs.member[_e3187_];
                                                    phi_7290_ = _e3191_;
                                                } else {
                                                    phi_7290_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e3193_ = phi_7290_;
                                                phi_7291_ = _e3193_;
                                            }
                                            let _e3195_ = phi_7291_;
                                            let _e3210_ = local_2_;
                                            let _e3215_ = local_3_;
                                            let _e3220_ = local_4_;
                                            let _e3225_ = local_5_;
                                            let _e3234_ = local_6_;
                                            let _e3239_ = local_7_;
                                            let _e3244_ = local_8_;
                                            let _e3249_ = local_9_;
                                            let _e3256_ = bitcast<u32>((((_e203_.x * _e726_.x) + (_e189_.x * _e3210_.x)) + (_e196_.x * _e3234_.x)));
                                            let _e3257_ = (_e3256_ & 2139095040u);
                                            if (_e3257_ == 2139095040u) {
                                                phi_7346_ = true;
                                            } else {
                                                phi_7346_ = (_e3257_ == 0u);
                                            }
                                            let _e3261_ = phi_7346_;
                                            let _e3264_ = bitcast<u32>((((_e203_.y * _e726_.y) + (_e189_.y * _e3215_.y)) + (_e196_.y * _e3239_.y)));
                                            let _e3265_ = (_e3264_ & 2139095040u);
                                            if (_e3265_ == 2139095040u) {
                                                phi_7362_ = true;
                                            } else {
                                                phi_7362_ = (_e3265_ == 0u);
                                            }
                                            let _e3269_ = phi_7362_;
                                            let _e3272_ = bitcast<u32>((((_e203_.z * _e726_.z) + (_e189_.z * _e3220_.z)) + (_e196_.z * _e3244_.z)));
                                            let _e3273_ = (_e3272_ & 2139095040u);
                                            if (_e3273_ == 2139095040u) {
                                                phi_7378_ = true;
                                            } else {
                                                phi_7378_ = (_e3273_ == 0u);
                                            }
                                            let _e3277_ = phi_7378_;
                                            let _e3280_ = bitcast<u32>((((_e203_.w * _e726_.w) + (_e189_.w * _e3225_.w)) + (_e196_.w * _e3249_.w)));
                                            let _e3281_ = (_e3280_ & 2139095040u);
                                            if (_e3281_ == 2139095040u) {
                                                phi_7394_ = true;
                                            } else {
                                                phi_7394_ = (_e3281_ == 0u);
                                            }
                                            let _e3285_ = phi_7394_;
                                            if _e137_ {
                                                phi_7512_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e3297_ = local_10_;
                                                let _e3301_ = local_11_;
                                                let _e3305_ = local_12_;
                                                let _e3309_ = local_13_;
                                                let _e3317_ = local_14_;
                                                let _e3321_ = local_15_;
                                                let _e3325_ = local_16_;
                                                let _e3329_ = local_17_;
                                                let _e3336_ = bitcast<u32>((((_e203_.x * _e724_.x) + (_e189_.x * _e3297_.x)) + (_e196_.x * _e3317_.x)));
                                                let _e3337_ = (_e3336_ & 2139095040u);
                                                if (_e3337_ == 2139095040u) {
                                                    phi_7457_ = true;
                                                } else {
                                                    phi_7457_ = (_e3337_ == 0u);
                                                }
                                                let _e3341_ = phi_7457_;
                                                let _e3344_ = bitcast<u32>((((_e203_.y * _e724_.y) + (_e189_.y * _e3301_.y)) + (_e196_.y * _e3321_.y)));
                                                let _e3345_ = (_e3344_ & 2139095040u);
                                                if (_e3345_ == 2139095040u) {
                                                    phi_7473_ = true;
                                                } else {
                                                    phi_7473_ = (_e3345_ == 0u);
                                                }
                                                let _e3349_ = phi_7473_;
                                                let _e3352_ = bitcast<u32>((((_e203_.z * _e724_.z) + (_e189_.z * _e3305_.z)) + (_e196_.z * _e3325_.z)));
                                                let _e3353_ = (_e3352_ & 2139095040u);
                                                if (_e3353_ == 2139095040u) {
                                                    phi_7489_ = true;
                                                } else {
                                                    phi_7489_ = (_e3353_ == 0u);
                                                }
                                                let _e3357_ = phi_7489_;
                                                let _e3360_ = bitcast<u32>((((_e203_.w * _e724_.w) + (_e189_.w * _e3309_.w)) + (_e196_.w * _e3329_.w)));
                                                let _e3361_ = (_e3360_ & 2139095040u);
                                                if (_e3361_ == 2139095040u) {
                                                    phi_7505_ = true;
                                                } else {
                                                    phi_7505_ = (_e3361_ == 0u);
                                                }
                                                let _e3365_ = phi_7505_;
                                                phi_7512_ = vec4<f32>(bitcast<f32>(select(_e3336_, 0u, _e3341_)), bitcast<f32>(select(_e3344_, 0u, _e3349_)), bitcast<f32>(select(_e3352_, 0u, _e3357_)), bitcast<f32>(select(_e3360_, 0u, _e3365_)));
                                            }
                                            let _e3370_ = phi_7512_;
                                            let _e3371_ = bitcast<u32>(bitcast<f32>(select(_e3256_, 0u, _e3261_)));
                                            let _e3372_ = (_e3371_ & 2139095040u);
                                            if (_e3372_ == 2139095040u) {
                                                phi_7523_ = true;
                                            } else {
                                                phi_7523_ = (_e3372_ == 0u);
                                            }
                                            let _e3376_ = phi_7523_;
                                            let _e3378_ = bitcast<f32>(select(_e3371_, 0u, _e3376_));
                                            let _e3379_ = bitcast<u32>(bitcast<f32>(select(_e3264_, 0u, _e3269_)));
                                            let _e3380_ = (_e3379_ & 2139095040u);
                                            if (_e3380_ == 2139095040u) {
                                                phi_7539_ = true;
                                            } else {
                                                phi_7539_ = (_e3380_ == 0u);
                                            }
                                            let _e3384_ = phi_7539_;
                                            let _e3386_ = bitcast<f32>(select(_e3379_, 0u, _e3384_));
                                            let _e3387_ = bitcast<u32>(bitcast<f32>(select(_e3272_, 0u, _e3277_)));
                                            let _e3388_ = (_e3387_ & 2139095040u);
                                            if (_e3388_ == 2139095040u) {
                                                phi_7555_ = true;
                                            } else {
                                                phi_7555_ = (_e3388_ == 0u);
                                            }
                                            let _e3392_ = phi_7555_;
                                            let _e3394_ = bitcast<f32>(select(_e3387_, 0u, _e3392_));
                                            let _e3395_ = bitcast<u32>(bitcast<f32>(select(_e3280_, 0u, _e3285_)));
                                            let _e3396_ = (_e3395_ & 2139095040u);
                                            if (_e3396_ == 2139095040u) {
                                                phi_7571_ = true;
                                            } else {
                                                phi_7571_ = (_e3396_ == 0u);
                                            }
                                            let _e3400_ = phi_7571_;
                                            let _e3402_ = bitcast<f32>(select(_e3395_, 0u, _e3400_));
                                            if _e137_ {
                                                phi_8419_ = type_31_(array<vec4<f32>, 4>((_e3186_ * _e3378_), (_e3186_ * _e3386_), (_e3186_ * _e3394_), (_e3186_ * _e3402_)), vec4<f32>(((((_e3186_.x * _e210_.x) + (_e3186_.y * _e210_.y)) + (_e3186_.z * _e210_.z)) + (_e3186_.w * _e210_.w)), ((((_e3186_.x * _e217_.x) + (_e3186_.y * _e217_.y)) + (_e3186_.z * _e217_.z)) + (_e3186_.w * _e217_.w)), ((((_e3186_.x * _e224_.x) + (_e3186_.y * _e224_.y)) + (_e3186_.z * _e224_.z)) + (_e3186_.w * _e224_.w)), ((((_e3186_.x * _e231_.x) + (_e3186_.y * _e231_.y)) + (_e3186_.z * _e231_.z)) + (_e3186_.w * _e231_.w))), vec4<f32>(0f, 0f, 0f, 0f), 0f);
                                            } else {
                                                let _e3404_ = bitcast<u32>(_e3370_.x);
                                                let _e3405_ = (_e3404_ & 2139095040u);
                                                if (_e3405_ == 2139095040u) {
                                                    phi_7658_ = true;
                                                } else {
                                                    phi_7658_ = (_e3405_ == 0u);
                                                }
                                                let _e3409_ = phi_7658_;
                                                let _e3411_ = bitcast<f32>(select(_e3404_, 0u, _e3409_));
                                                let _e3413_ = bitcast<u32>(_e3370_.y);
                                                let _e3414_ = (_e3413_ & 2139095040u);
                                                if (_e3414_ == 2139095040u) {
                                                    phi_7675_ = true;
                                                } else {
                                                    phi_7675_ = (_e3414_ == 0u);
                                                }
                                                let _e3418_ = phi_7675_;
                                                let _e3420_ = bitcast<f32>(select(_e3413_, 0u, _e3418_));
                                                let _e3422_ = bitcast<u32>(_e3370_.z);
                                                let _e3423_ = (_e3422_ & 2139095040u);
                                                if (_e3423_ == 2139095040u) {
                                                    phi_7692_ = true;
                                                } else {
                                                    phi_7692_ = (_e3423_ == 0u);
                                                }
                                                let _e3427_ = phi_7692_;
                                                let _e3429_ = bitcast<f32>(select(_e3422_, 0u, _e3427_));
                                                let _e3431_ = bitcast<u32>(_e3370_.w);
                                                let _e3432_ = (_e3431_ & 2139095040u);
                                                if (_e3432_ == 2139095040u) {
                                                    phi_7709_ = true;
                                                } else {
                                                    phi_7709_ = (_e3432_ == 0u);
                                                }
                                                let _e3436_ = phi_7709_;
                                                let _e3438_ = bitcast<f32>(select(_e3431_, 0u, _e3436_));
                                                let _e3439_ = bitcast<u32>(_e3378_);
                                                let _e3440_ = (_e3439_ & 2139095040u);
                                                if (_e3440_ == 2139095040u) {
                                                    phi_7725_ = true;
                                                } else {
                                                    phi_7725_ = (_e3440_ == 0u);
                                                }
                                                let _e3444_ = phi_7725_;
                                                let _e3446_ = bitcast<f32>(select(_e3439_, 0u, _e3444_));
                                                let _e3447_ = bitcast<u32>(_e3386_);
                                                let _e3448_ = (_e3447_ & 2139095040u);
                                                if (_e3448_ == 2139095040u) {
                                                    phi_7741_ = true;
                                                } else {
                                                    phi_7741_ = (_e3448_ == 0u);
                                                }
                                                let _e3452_ = phi_7741_;
                                                let _e3454_ = bitcast<f32>(select(_e3447_, 0u, _e3452_));
                                                let _e3455_ = bitcast<u32>(_e3394_);
                                                let _e3456_ = (_e3455_ & 2139095040u);
                                                if (_e3456_ == 2139095040u) {
                                                    phi_7757_ = true;
                                                } else {
                                                    phi_7757_ = (_e3456_ == 0u);
                                                }
                                                let _e3460_ = phi_7757_;
                                                let _e3462_ = bitcast<f32>(select(_e3455_, 0u, _e3460_));
                                                let _e3463_ = bitcast<u32>(_e3402_);
                                                let _e3464_ = (_e3463_ & 2139095040u);
                                                if (_e3464_ == 2139095040u) {
                                                    phi_7773_ = true;
                                                } else {
                                                    phi_7773_ = (_e3464_ == 0u);
                                                }
                                                let _e3468_ = phi_7773_;
                                                let _e3470_ = bitcast<f32>(select(_e3463_, 0u, _e3468_));
                                                let _e3515_ = bitcast<u32>((((_e210_.x * _e3446_) + (_e217_.x * _e3454_)) + ((_e224_.x * _e3462_) + (_e231_.x * _e3470_))));
                                                let _e3516_ = (_e3515_ & 2139095040u);
                                                if (_e3516_ == 2139095040u) {
                                                    phi_7833_ = true;
                                                } else {
                                                    phi_7833_ = (_e3516_ == 0u);
                                                }
                                                let _e3520_ = phi_7833_;
                                                let _e3522_ = bitcast<f32>(select(_e3515_, 0u, _e3520_));
                                                let _e3523_ = bitcast<u32>((((_e210_.y * _e3446_) + (_e217_.y * _e3454_)) + ((_e224_.y * _e3462_) + (_e231_.y * _e3470_))));
                                                let _e3524_ = (_e3523_ & 2139095040u);
                                                if (_e3524_ == 2139095040u) {
                                                    phi_7849_ = true;
                                                } else {
                                                    phi_7849_ = (_e3524_ == 0u);
                                                }
                                                let _e3528_ = phi_7849_;
                                                let _e3530_ = bitcast<f32>(select(_e3523_, 0u, _e3528_));
                                                let _e3531_ = bitcast<u32>((((_e210_.z * _e3446_) + (_e217_.z * _e3454_)) + ((_e224_.z * _e3462_) + (_e231_.z * _e3470_))));
                                                let _e3532_ = (_e3531_ & 2139095040u);
                                                if (_e3532_ == 2139095040u) {
                                                    phi_7865_ = true;
                                                } else {
                                                    phi_7865_ = (_e3532_ == 0u);
                                                }
                                                let _e3536_ = phi_7865_;
                                                let _e3538_ = bitcast<f32>(select(_e3531_, 0u, _e3536_));
                                                let _e3539_ = bitcast<u32>((((_e210_.w * _e3446_) + (_e217_.w * _e3454_)) + ((_e224_.w * _e3462_) + (_e231_.w * _e3470_))));
                                                let _e3540_ = (_e3539_ & 2139095040u);
                                                if (_e3540_ == 2139095040u) {
                                                    phi_7881_ = true;
                                                } else {
                                                    phi_7881_ = (_e3540_ == 0u);
                                                }
                                                let _e3544_ = phi_7881_;
                                                let _e3546_ = bitcast<f32>(select(_e3539_, 0u, _e3544_));
                                                let _e3547_ = bitcast<u32>(_e3411_);
                                                let _e3548_ = (_e3547_ & 2139095040u);
                                                if (_e3548_ == 2139095040u) {
                                                    phi_7897_ = true;
                                                } else {
                                                    phi_7897_ = (_e3548_ == 0u);
                                                }
                                                let _e3552_ = phi_7897_;
                                                let _e3554_ = bitcast<f32>(select(_e3547_, 0u, _e3552_));
                                                let _e3555_ = bitcast<u32>(_e3420_);
                                                let _e3556_ = (_e3555_ & 2139095040u);
                                                if (_e3556_ == 2139095040u) {
                                                    phi_7913_ = true;
                                                } else {
                                                    phi_7913_ = (_e3556_ == 0u);
                                                }
                                                let _e3560_ = phi_7913_;
                                                let _e3562_ = bitcast<f32>(select(_e3555_, 0u, _e3560_));
                                                let _e3563_ = bitcast<u32>(_e3429_);
                                                let _e3564_ = (_e3563_ & 2139095040u);
                                                if (_e3564_ == 2139095040u) {
                                                    phi_7929_ = true;
                                                } else {
                                                    phi_7929_ = (_e3564_ == 0u);
                                                }
                                                let _e3568_ = phi_7929_;
                                                let _e3570_ = bitcast<f32>(select(_e3563_, 0u, _e3568_));
                                                let _e3571_ = bitcast<u32>(_e3438_);
                                                let _e3572_ = (_e3571_ & 2139095040u);
                                                if (_e3572_ == 2139095040u) {
                                                    phi_7945_ = true;
                                                } else {
                                                    phi_7945_ = (_e3572_ == 0u);
                                                }
                                                let _e3576_ = phi_7945_;
                                                let _e3578_ = bitcast<f32>(select(_e3571_, 0u, _e3576_));
                                                let _e3607_ = bitcast<u32>((((_e210_.x * _e3554_) + (_e217_.x * _e3562_)) + ((_e224_.x * _e3570_) + (_e231_.x * _e3578_))));
                                                let _e3608_ = (_e3607_ & 2139095040u);
                                                if (_e3608_ == 2139095040u) {
                                                    phi_8005_ = true;
                                                } else {
                                                    phi_8005_ = (_e3608_ == 0u);
                                                }
                                                let _e3612_ = phi_8005_;
                                                let _e3614_ = bitcast<f32>(select(_e3607_, 0u, _e3612_));
                                                let _e3615_ = bitcast<u32>((((_e210_.y * _e3554_) + (_e217_.y * _e3562_)) + ((_e224_.y * _e3570_) + (_e231_.y * _e3578_))));
                                                let _e3616_ = (_e3615_ & 2139095040u);
                                                if (_e3616_ == 2139095040u) {
                                                    phi_8021_ = true;
                                                } else {
                                                    phi_8021_ = (_e3616_ == 0u);
                                                }
                                                let _e3620_ = phi_8021_;
                                                let _e3622_ = bitcast<f32>(select(_e3615_, 0u, _e3620_));
                                                let _e3623_ = bitcast<u32>((((_e210_.z * _e3554_) + (_e217_.z * _e3562_)) + ((_e224_.z * _e3570_) + (_e231_.z * _e3578_))));
                                                let _e3624_ = (_e3623_ & 2139095040u);
                                                if (_e3624_ == 2139095040u) {
                                                    phi_8037_ = true;
                                                } else {
                                                    phi_8037_ = (_e3624_ == 0u);
                                                }
                                                let _e3628_ = phi_8037_;
                                                let _e3630_ = bitcast<f32>(select(_e3623_, 0u, _e3628_));
                                                let _e3631_ = bitcast<u32>((((_e210_.w * _e3554_) + (_e217_.w * _e3562_)) + ((_e224_.w * _e3570_) + (_e231_.w * _e3578_))));
                                                let _e3632_ = (_e3631_ & 2139095040u);
                                                if (_e3632_ == 2139095040u) {
                                                    phi_8053_ = true;
                                                } else {
                                                    phi_8053_ = (_e3632_ == 0u);
                                                }
                                                let _e3636_ = phi_8053_;
                                                let _e3638_ = bitcast<f32>(select(_e3631_, 0u, _e3636_));
                                                if (_e238_.x >= 0f) {
                                                    phi_8064_ = (_e238_.x <= 2f);
                                                } else {
                                                    phi_8064_ = false;
                                                }
                                                let _e3642_ = phi_8064_;
                                                let _e3643_ = bitcast<u32>(_e238_.x);
                                                let _e3644_ = (_e3643_ & 2139095040u);
                                                let _e3645_ = (_e3644_ == 2139095040u);
                                                if _e3645_ {
                                                    if ((_e3643_ & 2147483647u) > 2139095040u) {
                                                        phi_8130_ = 0f;
                                                    } else {
                                                        if ((_e3643_ & 2147483648u) == 0u) {
                                                            phi_8129_ = 2f;
                                                        } else {
                                                            phi_8129_ = 0f;
                                                        }
                                                        let _e3662_ = phi_8129_;
                                                        phi_8130_ = _e3662_;
                                                    }
                                                    let _e3664_ = phi_8130_;
                                                    phi_8189_ = _e3664_;
                                                } else {
                                                    if (_e238_.x < 0f) {
                                                        phi_8188_ = 0f;
                                                    } else {
                                                        if (_e238_.x > 2f) {
                                                            phi_8187_ = 2f;
                                                        } else {
                                                            if _e3645_ {
                                                                phi_8181_ = true;
                                                            } else {
                                                                phi_8181_ = (_e3644_ == 0u);
                                                            }
                                                            let _e3650_ = phi_8181_;
                                                            phi_8187_ = bitcast<f32>(select(_e3643_, 0u, _e3650_));
                                                        }
                                                        let _e3654_ = phi_8187_;
                                                        phi_8188_ = _e3654_;
                                                    }
                                                    let _e3656_ = phi_8188_;
                                                    phi_8189_ = _e3656_;
                                                }
                                                let _e3666_ = phi_8189_;
                                                let _e3671_ = ((_e3522_ + _e3614_) * 0.5f);
                                                let _e3672_ = ((_e3530_ + _e3622_) * 0.5f);
                                                let _e3673_ = ((_e3538_ + _e3630_) * 0.5f);
                                                let _e3674_ = ((_e3546_ + _e3638_) * 0.5f);
                                                if _e3642_ {
                                                    phi_8232_ = (((((_e3186_.x * (_e3671_ - _e3522_)) + (_e3186_.y * (_e3672_ - _e3530_))) + (_e3186_.z * (_e3673_ - _e3538_))) + (_e3186_.w * (_e3674_ - _e3546_))) + ((((_e3195_.x * (_e3671_ - _e3614_)) + (_e3195_.y * (_e3672_ - _e3622_))) + (_e3195_.z * (_e3673_ - _e3630_))) + (_e3195_.w * (_e3674_ - _e3638_))));
                                                } else {
                                                    phi_8232_ = 0f;
                                                }
                                                let _e3707_ = phi_8232_;
                                                let _e3708_ = (0.5f * _e3666_);
                                                let _e3709_ = (1f - _e3708_);
                                                let _e3726_ = ((_e3186_.x * _e3709_) + (_e3195_.x * _e3708_));
                                                let _e3727_ = ((_e3186_.y * _e3709_) + (_e3195_.y * _e3708_));
                                                let _e3728_ = ((_e3186_.z * _e3709_) + (_e3195_.z * _e3708_));
                                                let _e3729_ = ((_e3186_.w * _e3709_) + (_e3195_.w * _e3708_));
                                                let _e3738_ = ((_e3195_.x * _e3709_) + (_e3186_.x * _e3708_));
                                                let _e3739_ = ((_e3195_.y * _e3709_) + (_e3186_.y * _e3708_));
                                                let _e3740_ = ((_e3195_.z * _e3709_) + (_e3186_.z * _e3708_));
                                                let _e3741_ = ((_e3195_.w * _e3709_) + (_e3186_.w * _e3708_));
                                                phi_8419_ = type_31_(array<vec4<f32>, 4>(vec4<f32>(((_e3726_ * _e3378_) + (_e3738_ * _e3411_)), ((_e3727_ * _e3378_) + (_e3739_ * _e3411_)), ((_e3728_ * _e3378_) + (_e3740_ * _e3411_)), ((_e3729_ * _e3378_) + (_e3741_ * _e3411_))), vec4<f32>(((_e3726_ * _e3386_) + (_e3738_ * _e3420_)), ((_e3727_ * _e3386_) + (_e3739_ * _e3420_)), ((_e3728_ * _e3386_) + (_e3740_ * _e3420_)), ((_e3729_ * _e3386_) + (_e3741_ * _e3420_))), vec4<f32>(((_e3726_ * _e3394_) + (_e3738_ * _e3429_)), ((_e3727_ * _e3394_) + (_e3739_ * _e3429_)), ((_e3728_ * _e3394_) + (_e3740_ * _e3429_)), ((_e3729_ * _e3394_) + (_e3741_ * _e3429_))), vec4<f32>(((_e3726_ * _e3402_) + (_e3738_ * _e3438_)), ((_e3727_ * _e3402_) + (_e3739_ * _e3438_)), ((_e3728_ * _e3402_) + (_e3740_ * _e3438_)), ((_e3729_ * _e3402_) + (_e3741_ * _e3438_)))), vec4<f32>(((((_e3726_ * _e210_.x) + (_e3727_ * _e210_.y)) + (_e3728_ * _e210_.z)) + (_e3729_ * _e210_.w)), ((((_e3726_ * _e217_.x) + (_e3727_ * _e217_.y)) + (_e3728_ * _e217_.z)) + (_e3729_ * _e217_.w)), ((((_e3726_ * _e224_.x) + (_e3727_ * _e224_.y)) + (_e3728_ * _e224_.z)) + (_e3729_ * _e224_.w)), ((((_e3726_ * _e231_.x) + (_e3727_ * _e231_.y)) + (_e3728_ * _e231_.z)) + (_e3729_ * _e231_.w))), vec4<f32>(((((_e3738_ * _e210_.x) + (_e3739_ * _e210_.y)) + (_e3740_ * _e210_.z)) + (_e3741_ * _e210_.w)), ((((_e3738_ * _e217_.x) + (_e3739_ * _e217_.y)) + (_e3740_ * _e217_.z)) + (_e3741_ * _e217_.w)), ((((_e3738_ * _e224_.x) + (_e3739_ * _e224_.y)) + (_e3740_ * _e224_.z)) + (_e3741_ * _e224_.w)), ((((_e3738_ * _e231_.x) + (_e3739_ * _e231_.y)) + (_e3740_ * _e231_.z)) + (_e3741_ * _e231_.w))), _e3707_);
                                            }
                                            let _e3910_ = phi_8419_;
                                            let _e3925_ = local_18_;
                                            let _e3930_ = local_19_;
                                            let _e3935_ = local_20_;
                                            let _e3940_ = local_21_;
                                            let _e3953_ = local_22_;
                                            let _e3957_ = local_23_;
                                            let _e3961_ = local_24_;
                                            let _e3965_ = local_25_;
                                            if _e137_ {
                                                phi_8544_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_8545_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_8546_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                phi_8544_ = (_e3910_.member_2_ * _e196_);
                                                phi_8545_ = (_e3910_.member_2_ * _e189_);
                                                phi_8546_ = (_e3910_.member_2_ * _e203_);
                                            }
                                            let _e4005_ = phi_8544_;
                                            let _e4007_ = phi_8545_;
                                            let _e4009_ = phi_8546_;
                                            if ((_e135_ & 2u) != 0u) {
                                                let _e4012_ = ((_e303_ * _e289_) + (_e302_ * _e290_));
                                                let _e4013_ = (_e4012_ < _e103_);
                                                if _e4013_ {
                                                    if _e4013_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4016_ = upstream_adjs.member[_e4012_];
                                                    phi_8564_ = _e4016_;
                                                } else {
                                                    phi_8564_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4018_ = phi_8564_;
                                                let _e4021_ = (_e4012_ + 1u);
                                                let _e4022_ = (_e4021_ < _e103_);
                                                if _e4022_ {
                                                    if _e4022_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4025_ = upstream_adjs.member[_e4021_];
                                                    phi_8579_ = _e4025_;
                                                } else {
                                                    phi_8579_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4027_ = phi_8579_;
                                                if _e137_ {
                                                    phi_8641_ = _e4005_;
                                                    phi_8642_ = _e4007_;
                                                } else {
                                                    let _e4030_ = (_e4012_ + 2u);
                                                    let _e4031_ = (_e4030_ < _e103_);
                                                    if _e4031_ {
                                                        if _e4031_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e4034_ = upstream_adjs.member[_e4030_];
                                                        phi_8597_ = _e4034_;
                                                    } else {
                                                        phi_8597_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e4036_ = phi_8597_;
                                                    let _e4038_ = (_e4012_ + 3u);
                                                    let _e4039_ = (_e4038_ < _e103_);
                                                    if _e4039_ {
                                                        if _e4039_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e4042_ = upstream_adjs.member[_e4038_];
                                                        phi_8625_ = _e4042_;
                                                    } else {
                                                        phi_8625_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e4044_ = phi_8625_;
                                                    phi_8641_ = (_e4005_ + _e4044_);
                                                    phi_8642_ = (_e4007_ + _e4036_);
                                                }
                                                let _e4047_ = phi_8641_;
                                                let _e4049_ = phi_8642_;
                                                phi_8643_ = _e4047_;
                                                phi_8644_ = _e4049_;
                                                phi_8645_ = (vec4<f32>((_e3910_.member_1_.x * _e196_.x), (_e3910_.member_1_.y * _e196_.y), (_e3910_.member_1_.z * _e196_.z), (_e3910_.member_1_.w * _e196_.w)) + _e4027_);
                                                phi_8646_ = (vec4<f32>((_e3910_.member_1_.x * _e189_.x), (_e3910_.member_1_.y * _e189_.y), (_e3910_.member_1_.z * _e189_.z), (_e3910_.member_1_.w * _e189_.w)) + _e4018_);
                                            } else {
                                                phi_8643_ = _e4005_;
                                                phi_8644_ = _e4007_;
                                                phi_8645_ = (_e3910_.member_1_ * _e196_);
                                                phi_8646_ = (_e3910_.member_1_ * _e189_);
                                            }
                                            let _e4051_ = phi_8643_;
                                            let _e4053_ = phi_8644_;
                                            let _e4055_ = phi_8645_;
                                            let _e4057_ = phi_8646_;
                                            phi_8647_ = _e4051_;
                                            phi_8648_ = _e4053_;
                                            phi_8649_ = _e4055_;
                                            phi_8650_ = _e4057_;
                                            phi_8651_ = _e4009_;
                                            phi_8652_ = (_e3910_.member_1_ * _e203_);
                                            phi_8653_ = vec4<f32>(((_e3910_.member_1_.x * _e726_.x) + (_e3910_.member_2_.x * _e724_.x)), ((_e3910_.member_1_.y * _e726_.y) + (_e3910_.member_2_.y * _e724_.y)), ((_e3910_.member_1_.z * _e726_.z) + (_e3910_.member_2_.z * _e724_.z)), ((_e3910_.member_1_.w * _e726_.w) + (_e3910_.member_2_.w * _e724_.w)));
                                            phi_8654_ = vec4<f32>(((_e3910_.member_1_.x * _e3234_.x) + (_e3910_.member_2_.x * _e3953_.x)), ((_e3910_.member_1_.y * _e3239_.y) + (_e3910_.member_2_.y * _e3957_.y)), ((_e3910_.member_1_.z * _e3244_.z) + (_e3910_.member_2_.z * _e3961_.z)), ((_e3910_.member_1_.w * _e3249_.w) + (_e3910_.member_2_.w * _e3965_.w)));
                                            phi_8655_ = vec4<f32>(((_e3910_.member_1_.x * _e3210_.x) + (_e3910_.member_2_.x * _e3925_.x)), ((_e3910_.member_1_.y * _e3215_.y) + (_e3910_.member_2_.y * _e3930_.y)), ((_e3910_.member_1_.z * _e3220_.z) + (_e3910_.member_2_.z * _e3935_.z)), ((_e3910_.member_1_.w * _e3225_.w) + (_e3910_.member_2_.w * _e3940_.w)));
                                            phi_8656_ = _e3910_.member_3_;
                                            phi_8657_ = _e3910_.member;
                                            phi_8658_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8659_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e4107_ = phi_8647_;
                                        let _e4109_ = phi_8648_;
                                        let _e4111_ = phi_8649_;
                                        let _e4113_ = phi_8650_;
                                        let _e4115_ = phi_8651_;
                                        let _e4117_ = phi_8652_;
                                        let _e4119_ = phi_8653_;
                                        let _e4121_ = phi_8654_;
                                        let _e4123_ = phi_8655_;
                                        let _e4125_ = phi_8656_;
                                        let _e4127_ = phi_8657_;
                                        let _e4129_ = phi_8658_;
                                        let _e4131_ = phi_8659_;
                                        phi_8660_ = _e4107_;
                                        phi_8661_ = _e4109_;
                                        phi_8662_ = _e4111_;
                                        phi_8663_ = _e4113_;
                                        phi_8664_ = _e4115_;
                                        phi_8665_ = _e4117_;
                                        phi_8666_ = _e4119_;
                                        phi_8667_ = _e4121_;
                                        phi_8668_ = _e4123_;
                                        phi_8669_ = _e4125_;
                                        phi_8670_ = _e4127_;
                                        phi_8671_ = _e4129_;
                                        phi_8672_ = _e4131_;
                                    } else {
                                        phi_8660_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8661_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8662_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8663_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8664_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8665_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8666_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8667_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8668_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8669_ = 0f;
                                        phi_8670_ = array<vec4<f32>, 4>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                        phi_8671_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8672_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e4133_ = phi_8660_;
                                    let _e4135_ = phi_8661_;
                                    let _e4137_ = phi_8662_;
                                    let _e4139_ = phi_8663_;
                                    let _e4141_ = phi_8664_;
                                    let _e4143_ = phi_8665_;
                                    let _e4145_ = phi_8666_;
                                    let _e4147_ = phi_8667_;
                                    let _e4149_ = phi_8668_;
                                    let _e4151_ = phi_8669_;
                                    let _e4153_ = phi_8670_;
                                    let _e4155_ = phi_8671_;
                                    let _e4157_ = phi_8672_;
                                    phi_19952_ = _e3178_;
                                    phi_8674_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8677_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8679_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8681_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8683_ = _e4141_;
                                    phi_8685_ = _e4143_;
                                    phi_8687_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8689_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8691_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8693_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8695_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8697_ = 0u;
                                    loop {
                                        let _e4159_ = phi_19952_;
                                        let _e4161_ = phi_8674_;
                                        let _e4163_ = phi_8677_;
                                        let _e4165_ = phi_8679_;
                                        let _e4167_ = phi_8681_;
                                        let _e4169_ = phi_8683_;
                                        let _e4171_ = phi_8685_;
                                        let _e4173_ = phi_8687_;
                                        let _e4175_ = phi_8689_;
                                        let _e4177_ = phi_8691_;
                                        let _e4179_ = phi_8693_;
                                        let _e4181_ = phi_8695_;
                                        let _e4183_ = phi_8697_;
                                        local_42_ = _e4171_;
                                        local_43_ = _e4171_;
                                        local_44_ = _e4171_;
                                        local_45_ = _e4171_;
                                        local_46_ = _e4169_;
                                        local_47_ = _e4169_;
                                        local_48_ = _e4169_;
                                        local_49_ = _e4169_;
                                        local_50_ = _e4171_;
                                        local_51_ = _e4169_;
                                        local_52_ = _e4171_;
                                        local_53_ = _e4169_;
                                        local_54_ = _e4171_;
                                        local_55_ = _e4169_;
                                        local_56_ = _e4171_;
                                        local_57_ = _e4169_;
                                        local_58_ = _e4171_;
                                        local_59_ = _e4171_;
                                        local_60_ = _e4171_;
                                        local_61_ = _e4171_;
                                        local_62_ = _e4171_;
                                        local_63_ = _e4171_;
                                        local_64_ = _e4171_;
                                        local_65_ = _e4167_;
                                        local_66_ = _e4167_;
                                        local_67_ = _e4167_;
                                        local_68_ = _e4167_;
                                        local_69_ = _e4165_;
                                        local_70_ = _e4165_;
                                        local_71_ = _e4165_;
                                        local_72_ = _e4165_;
                                        local_73_ = _e4163_;
                                        local_74_ = _e4163_;
                                        local_75_ = _e4163_;
                                        local_76_ = _e4163_;
                                        local_77_ = _e4161_;
                                        local_78_ = _e4161_;
                                        local_79_ = _e4161_;
                                        local_80_ = _e4161_;
                                        local_81_ = _e4167_;
                                        local_82_ = _e4167_;
                                        local_83_ = _e4167_;
                                        local_84_ = _e4167_;
                                        local_85_ = _e4163_;
                                        local_86_ = _e4163_;
                                        local_87_ = _e4163_;
                                        local_88_ = _e4163_;
                                        local_89_ = _e4181_;
                                        local_90_ = _e4181_;
                                        local_91_ = _e4181_;
                                        local_92_ = _e4181_;
                                        local_93_ = _e4179_;
                                        local_94_ = _e4179_;
                                        local_95_ = _e4179_;
                                        local_96_ = _e4179_;
                                        local_97_ = _e4177_;
                                        local_98_ = _e4177_;
                                        local_99_ = _e4177_;
                                        local_100_ = _e4177_;
                                        local_101_ = _e4175_;
                                        local_102_ = _e4175_;
                                        local_103_ = _e4175_;
                                        local_104_ = _e4175_;
                                        local_105_ = _e4173_;
                                        local_106_ = _e4173_;
                                        local_107_ = _e4173_;
                                        local_108_ = _e4173_;
                                        let _e4184_ = (_e4183_ < 4u);
                                        if _e4184_ {
                                            let _e4185_ = (_e4183_ & 3u);
                                            switch bitcast<i32>(_e4185_) {
                                                case 0: {
                                                    phi_8715_ = _e154_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8715_ = _e154_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8715_ = _e154_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8715_ = _e154_.w;
                                                    break;
                                                }
                                            }
                                            let _e4192_ = phi_8715_;
                                            let _e4193_ = bitcast<u32>(_e4192_);
                                            let _e4194_ = (_e4193_ & 2139095040u);
                                            let _e4195_ = (_e4194_ == 2139095040u);
                                            if _e4195_ {
                                                if ((_e4193_ & 2147483647u) > 2139095040u) {
                                                    phi_8781_ = 0.00001f;
                                                } else {
                                                    if ((_e4193_ & 2147483648u) == 0u) {
                                                        phi_8780_ = 64f;
                                                    } else {
                                                        phi_8780_ = 0.00001f;
                                                    }
                                                    let _e4212_ = phi_8780_;
                                                    phi_8781_ = _e4212_;
                                                }
                                                let _e4214_ = phi_8781_;
                                                phi_8840_ = _e4214_;
                                            } else {
                                                if (_e4192_ < 0.00001f) {
                                                    phi_8839_ = 0.00001f;
                                                } else {
                                                    if (_e4192_ > 64f) {
                                                        phi_8838_ = 64f;
                                                    } else {
                                                        if _e4195_ {
                                                            phi_8832_ = true;
                                                        } else {
                                                            phi_8832_ = (_e4194_ == 0u);
                                                        }
                                                        let _e4200_ = phi_8832_;
                                                        phi_8838_ = bitcast<f32>(select(_e4193_, 0u, _e4200_));
                                                    }
                                                    let _e4204_ = phi_8838_;
                                                    phi_8839_ = _e4204_;
                                                }
                                                let _e4206_ = phi_8839_;
                                                phi_8840_ = _e4206_;
                                            }
                                            let _e4216_ = phi_8840_;
                                            switch bitcast<i32>(_e4185_) {
                                                case 0: {
                                                    phi_8851_ = _e161_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8851_ = _e161_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8851_ = _e161_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8851_ = _e161_.w;
                                                    break;
                                                }
                                            }
                                            let _e4223_ = phi_8851_;
                                            let _e4224_ = bitcast<u32>(_e4223_);
                                            let _e4225_ = (_e4224_ & 2139095040u);
                                            let _e4226_ = (_e4225_ == 2139095040u);
                                            if _e4226_ {
                                                if ((_e4224_ & 2147483647u) > 2139095040u) {
                                                    phi_8917_ = 0f;
                                                } else {
                                                    if ((_e4224_ & 2147483648u) == 0u) {
                                                        phi_8916_ = 8f;
                                                    } else {
                                                        phi_8916_ = 0f;
                                                    }
                                                    let _e4243_ = phi_8916_;
                                                    phi_8917_ = _e4243_;
                                                }
                                                let _e4245_ = phi_8917_;
                                                phi_8976_ = _e4245_;
                                            } else {
                                                if (_e4223_ < 0f) {
                                                    phi_8975_ = 0f;
                                                } else {
                                                    if (_e4223_ > 8f) {
                                                        phi_8974_ = 8f;
                                                    } else {
                                                        if _e4226_ {
                                                            phi_8968_ = true;
                                                        } else {
                                                            phi_8968_ = (_e4225_ == 0u);
                                                        }
                                                        let _e4231_ = phi_8968_;
                                                        phi_8974_ = bitcast<f32>(select(_e4224_, 0u, _e4231_));
                                                    }
                                                    let _e4235_ = phi_8974_;
                                                    phi_8975_ = _e4235_;
                                                }
                                                let _e4237_ = phi_8975_;
                                                phi_8976_ = _e4237_;
                                            }
                                            let _e4247_ = phi_8976_;
                                            switch bitcast<i32>(_e4185_) {
                                                case 0: {
                                                    phi_8987_ = _e168_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8987_ = _e168_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8987_ = _e168_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8987_ = _e168_.w;
                                                    break;
                                                }
                                            }
                                            let _e4254_ = phi_8987_;
                                            let _e4255_ = bitcast<u32>(_e4254_);
                                            let _e4256_ = (_e4255_ & 2139095040u);
                                            let _e4257_ = (_e4256_ == 2139095040u);
                                            if _e4257_ {
                                                if ((_e4255_ & 2147483647u) > 2139095040u) {
                                                    phi_9054_ = 0f;
                                                } else {
                                                    if ((_e4255_ & 2147483648u) == 0u) {
                                                        phi_9053_ = 5f;
                                                    } else {
                                                        phi_9053_ = -5f;
                                                    }
                                                    let _e4274_ = phi_9053_;
                                                    phi_9054_ = _e4274_;
                                                }
                                                let _e4276_ = phi_9054_;
                                                phi_9113_ = _e4276_;
                                            } else {
                                                if (_e4254_ < -5f) {
                                                    phi_9112_ = -5f;
                                                } else {
                                                    if (_e4254_ > 5f) {
                                                        phi_9111_ = 5f;
                                                    } else {
                                                        if _e4257_ {
                                                            phi_9105_ = true;
                                                        } else {
                                                            phi_9105_ = (_e4256_ == 0u);
                                                        }
                                                        let _e4262_ = phi_9105_;
                                                        phi_9111_ = bitcast<f32>(select(_e4255_, 0u, _e4262_));
                                                    }
                                                    let _e4266_ = phi_9111_;
                                                    phi_9112_ = _e4266_;
                                                }
                                                let _e4268_ = phi_9112_;
                                                phi_9113_ = _e4268_;
                                            }
                                            let _e4278_ = phi_9113_;
                                            switch bitcast<i32>(_e4185_) {
                                                case 0: {
                                                    phi_9124_ = _e175_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_9124_ = _e175_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_9124_ = _e175_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_9124_ = _e175_.w;
                                                    break;
                                                }
                                            }
                                            let _e4285_ = phi_9124_;
                                            let _e4286_ = bitcast<u32>(_e4285_);
                                            let _e4287_ = (_e4286_ & 2139095040u);
                                            let _e4288_ = (_e4287_ == 2139095040u);
                                            if _e4288_ {
                                                if ((_e4286_ & 2147483647u) > 2139095040u) {
                                                    phi_9191_ = 0f;
                                                } else {
                                                    if ((_e4286_ & 2147483648u) == 0u) {
                                                        phi_9190_ = 5f;
                                                    } else {
                                                        phi_9190_ = -5f;
                                                    }
                                                    let _e4305_ = phi_9190_;
                                                    phi_9191_ = _e4305_;
                                                }
                                                let _e4307_ = phi_9191_;
                                                phi_9250_ = _e4307_;
                                            } else {
                                                if (_e4285_ < -5f) {
                                                    phi_9249_ = -5f;
                                                } else {
                                                    if (_e4285_ > 5f) {
                                                        phi_9248_ = 5f;
                                                    } else {
                                                        if _e4288_ {
                                                            phi_9242_ = true;
                                                        } else {
                                                            phi_9242_ = (_e4287_ == 0u);
                                                        }
                                                        let _e4293_ = phi_9242_;
                                                        phi_9248_ = bitcast<f32>(select(_e4286_, 0u, _e4293_));
                                                    }
                                                    let _e4297_ = phi_9248_;
                                                    phi_9249_ = _e4297_;
                                                }
                                                let _e4299_ = phi_9249_;
                                                phi_9250_ = _e4299_;
                                            }
                                            let _e4309_ = phi_9250_;
                                            switch bitcast<i32>(_e4185_) {
                                                case 0: {
                                                    phi_9261_ = _e182_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_9261_ = _e182_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_9261_ = _e182_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_9261_ = _e182_.w;
                                                    break;
                                                }
                                            }
                                            let _e4316_ = phi_9261_;
                                            let _e4317_ = bitcast<u32>(_e4316_);
                                            let _e4318_ = (_e4317_ & 2139095040u);
                                            let _e4319_ = (_e4318_ == 2139095040u);
                                            if _e4319_ {
                                                if ((_e4317_ & 2147483647u) > 2139095040u) {
                                                    phi_9327_ = 0f;
                                                } else {
                                                    if ((_e4317_ & 2147483648u) == 0u) {
                                                        phi_9326_ = 16f;
                                                    } else {
                                                        phi_9326_ = 0f;
                                                    }
                                                    let _e4336_ = phi_9326_;
                                                    phi_9327_ = _e4336_;
                                                }
                                                let _e4338_ = phi_9327_;
                                                phi_9386_ = _e4338_;
                                            } else {
                                                if (_e4316_ < 0f) {
                                                    phi_9385_ = 0f;
                                                } else {
                                                    if (_e4316_ > 16f) {
                                                        phi_9384_ = 16f;
                                                    } else {
                                                        if _e4319_ {
                                                            phi_9378_ = true;
                                                        } else {
                                                            phi_9378_ = (_e4318_ == 0u);
                                                        }
                                                        let _e4324_ = phi_9378_;
                                                        phi_9384_ = bitcast<f32>(select(_e4317_, 0u, _e4324_));
                                                    }
                                                    let _e4328_ = phi_9384_;
                                                    phi_9385_ = _e4328_;
                                                }
                                                let _e4330_ = phi_9385_;
                                                phi_9386_ = _e4330_;
                                            }
                                            let _e4340_ = phi_9386_;
                                            if _e285_ {
                                                switch bitcast<i32>(_e4185_) {
                                                    case 0: {
                                                        phi_9400_ = _e803_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9400_ = _e803_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9400_ = _e803_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9400_ = _e803_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4347_ = phi_9400_;
                                                phi_9401_ = _e4347_;
                                            } else {
                                                phi_9401_ = 0f;
                                            }
                                            let _e4349_ = phi_9401_;
                                            if _e285_ {
                                                switch bitcast<i32>(_e4185_) {
                                                    case 0: {
                                                        phi_9415_ = _e801_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9415_ = _e801_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9415_ = _e801_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9415_ = _e801_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4356_ = phi_9415_;
                                                phi_9416_ = _e4356_;
                                            } else {
                                                phi_9416_ = 0f;
                                            }
                                            let _e4358_ = phi_9416_;
                                            let _e4359_ = bitcast<u32>(_e4349_);
                                            let _e4360_ = (_e4359_ & 2139095040u);
                                            let _e4361_ = (_e4360_ == 2139095040u);
                                            if _e4361_ {
                                                if ((_e4359_ & 2147483647u) > 2139095040u) {
                                                    phi_9483_ = 0f;
                                                } else {
                                                    if ((_e4359_ & 2147483648u) == 0u) {
                                                        phi_9482_ = 64f;
                                                    } else {
                                                        phi_9482_ = -64f;
                                                    }
                                                    let _e4378_ = phi_9482_;
                                                    phi_9483_ = _e4378_;
                                                }
                                                let _e4380_ = phi_9483_;
                                                phi_9542_ = _e4380_;
                                            } else {
                                                if (_e4349_ < -64f) {
                                                    phi_9541_ = -64f;
                                                } else {
                                                    if (_e4349_ > 64f) {
                                                        phi_9540_ = 64f;
                                                    } else {
                                                        if _e4361_ {
                                                            phi_9534_ = true;
                                                        } else {
                                                            phi_9534_ = (_e4360_ == 0u);
                                                        }
                                                        let _e4366_ = phi_9534_;
                                                        phi_9540_ = bitcast<f32>(select(_e4359_, 0u, _e4366_));
                                                    }
                                                    let _e4370_ = phi_9540_;
                                                    phi_9541_ = _e4370_;
                                                }
                                                let _e4372_ = phi_9541_;
                                                phi_9542_ = _e4372_;
                                            }
                                            let _e4382_ = phi_9542_;
                                            let _e4383_ = bitcast<u32>(_e4358_);
                                            let _e4384_ = (_e4383_ & 2139095040u);
                                            let _e4385_ = (_e4384_ == 2139095040u);
                                            if _e4385_ {
                                                if ((_e4383_ & 2147483647u) > 2139095040u) {
                                                    phi_9609_ = 0f;
                                                } else {
                                                    if ((_e4383_ & 2147483648u) == 0u) {
                                                        phi_9608_ = 64f;
                                                    } else {
                                                        phi_9608_ = -64f;
                                                    }
                                                    let _e4402_ = phi_9608_;
                                                    phi_9609_ = _e4402_;
                                                }
                                                let _e4404_ = phi_9609_;
                                                phi_9668_ = _e4404_;
                                            } else {
                                                if (_e4358_ < -64f) {
                                                    phi_9667_ = -64f;
                                                } else {
                                                    if (_e4358_ > 64f) {
                                                        phi_9666_ = 64f;
                                                    } else {
                                                        if _e4385_ {
                                                            phi_9660_ = true;
                                                        } else {
                                                            phi_9660_ = (_e4384_ == 0u);
                                                        }
                                                        let _e4390_ = phi_9660_;
                                                        phi_9666_ = bitcast<f32>(select(_e4383_, 0u, _e4390_));
                                                    }
                                                    let _e4394_ = phi_9666_;
                                                    phi_9667_ = _e4394_;
                                                }
                                                let _e4396_ = phi_9667_;
                                                phi_9668_ = _e4396_;
                                            }
                                            let _e4406_ = phi_9668_;
                                            let _e4409_ = ((_e4278_ * _e4382_) + (_e4309_ * _e4406_));
                                            let _e4410_ = (_e4409_ >= -5f);
                                            if _e4410_ {
                                                phi_9677_ = (_e4409_ <= 5f);
                                            } else {
                                                phi_9677_ = false;
                                            }
                                            let _e4413_ = phi_9677_;
                                            let _e4414_ = select(-5f, _e4409_, _e4410_);
                                            let _e4416_ = select(5f, _e4414_, (_e4414_ <= 5f));
                                            let _e4418_ = bitcast<u32>((_e4416_ + 12582912f));
                                            let _e4422_ = (_e4416_ - f32((bitcast<i32>(_e4418_) - 1262485504i)));
                                            let _e4437_ = (bitcast<f32>(((_e4418_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e4422_)) * _e4422_)) * _e4422_)) * _e4422_)) * _e4422_)));
                                            let _e4438_ = (_e4216_ * _e4437_);
                                            if (_e4438_ >= 0.00001f) {
                                                phi_9714_ = (_e4438_ <= 64f);
                                            } else {
                                                phi_9714_ = false;
                                            }
                                            let _e4442_ = phi_9714_;
                                            let _e4443_ = bitcast<u32>(_e4438_);
                                            let _e4444_ = (_e4443_ & 2139095040u);
                                            let _e4445_ = (_e4444_ == 2139095040u);
                                            if _e4445_ {
                                                if ((_e4443_ & 2147483647u) > 2139095040u) {
                                                    phi_9780_ = 0.00001f;
                                                } else {
                                                    if ((_e4443_ & 2147483648u) == 0u) {
                                                        phi_9779_ = 64f;
                                                    } else {
                                                        phi_9779_ = 0.00001f;
                                                    }
                                                    let _e4462_ = phi_9779_;
                                                    phi_9780_ = _e4462_;
                                                }
                                                let _e4464_ = phi_9780_;
                                                phi_9839_ = _e4464_;
                                            } else {
                                                if (_e4438_ < 0.00001f) {
                                                    phi_9838_ = 0.00001f;
                                                } else {
                                                    if (_e4438_ > 64f) {
                                                        phi_9837_ = 64f;
                                                    } else {
                                                        if _e4445_ {
                                                            phi_9831_ = true;
                                                        } else {
                                                            phi_9831_ = (_e4444_ == 0u);
                                                        }
                                                        let _e4450_ = phi_9831_;
                                                        phi_9837_ = bitcast<f32>(select(_e4443_, 0u, _e4450_));
                                                    }
                                                    let _e4454_ = phi_9837_;
                                                    phi_9838_ = _e4454_;
                                                }
                                                let _e4456_ = phi_9838_;
                                                phi_9839_ = _e4456_;
                                            }
                                            let _e4466_ = phi_9839_;
                                            let _e4467_ = (_e4382_ > 0f);
                                            let _e4468_ = select(0f, _e4382_, _e4467_);
                                            let _e4470_ = (_e4247_ + (_e4340_ * _e4468_));
                                            if (_e4470_ >= 0f) {
                                                phi_9852_ = (_e4470_ <= 64f);
                                            } else {
                                                phi_9852_ = false;
                                            }
                                            let _e4474_ = phi_9852_;
                                            let _e4475_ = bitcast<u32>(_e4470_);
                                            let _e4476_ = (_e4475_ & 2139095040u);
                                            let _e4477_ = (_e4476_ == 2139095040u);
                                            if _e4477_ {
                                                if ((_e4475_ & 2147483647u) > 2139095040u) {
                                                    phi_9918_ = 0f;
                                                } else {
                                                    if ((_e4475_ & 2147483648u) == 0u) {
                                                        phi_9917_ = 64f;
                                                    } else {
                                                        phi_9917_ = 0f;
                                                    }
                                                    let _e4494_ = phi_9917_;
                                                    phi_9918_ = _e4494_;
                                                }
                                                let _e4496_ = phi_9918_;
                                                phi_9977_ = _e4496_;
                                            } else {
                                                if (_e4470_ < 0f) {
                                                    phi_9976_ = 0f;
                                                } else {
                                                    if (_e4470_ > 64f) {
                                                        phi_9975_ = 64f;
                                                    } else {
                                                        if _e4477_ {
                                                            phi_9969_ = true;
                                                        } else {
                                                            phi_9969_ = (_e4476_ == 0u);
                                                        }
                                                        let _e4482_ = phi_9969_;
                                                        phi_9975_ = bitcast<f32>(select(_e4475_, 0u, _e4482_));
                                                    }
                                                    let _e4486_ = phi_9975_;
                                                    phi_9976_ = _e4486_;
                                                }
                                                let _e4488_ = phi_9976_;
                                                phi_9977_ = _e4488_;
                                            }
                                            let _e4498_ = phi_9977_;
                                            let _e4501_ = (1f + (_e4466_ * (_e4466_ + _e4498_)));
                                            let _e4504_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4501_)));
                                            let _e4508_ = (_e4504_ + (_e4504_ * (1f - (_e4501_ * _e4504_))));
                                            let _e4512_ = (_e4508_ + (_e4508_ * (1f - (_e4501_ * _e4508_))));
                                            let _e4513_ = (_e4466_ * _e4512_);
                                            let _e4514_ = (_e4466_ * _e4513_);
                                            if _e294_ {
                                                switch bitcast<i32>(_e4185_) {
                                                    case 0: {
                                                        phi_10007_ = _e4139_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_10007_ = _e4139_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_10007_ = _e4139_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_10007_ = _e4139_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4521_ = phi_10007_;
                                                switch bitcast<i32>(_e4185_) {
                                                    case 0: {
                                                        phi_10018_ = _e4137_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_10018_ = _e4137_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_10018_ = _e4137_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_10018_ = _e4137_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4528_ = phi_10018_;
                                                switch bitcast<i32>(_e4185_) {
                                                    case 0: {
                                                        phi_10029_ = _e4157_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_10029_ = _e4157_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_10029_ = _e4157_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_10029_ = _e4157_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4535_ = phi_10029_;
                                                let _e4536_ = (_e4513_ + _e4513_);
                                                let _e4539_ = (_e4528_ - (_e4498_ * _e4535_));
                                                let _e4540_ = (_e4521_ - _e4535_);
                                                phi_10048_ = type_25_(((_e4512_ + _e4512_) - 1f), _e4536_, -(_e4536_), (1f - (_e4514_ + _e4514_)), ((_e4512_ * _e4539_) + (_e4513_ * _e4540_)), (_e4540_ - ((_e4513_ * _e4539_) + (_e4514_ * _e4540_))));
                                            } else {
                                                phi_10048_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4554_ = phi_10048_;
                                            let _e4559_ = ((_e132_ * 8u) + (((_e131_ * _e125_) + _e146_) * 16u));
                                            let _e4561_ = (_e4559_ + (_e4183_ * 2u));
                                            let _e4562_ = (_e140_ == 0u);
                                            if _e4562_ {
                                                phi_10079_ = array<f32, 2>(0f, 0f);
                                            } else {
                                                let _e4563_ = (_e4561_ + 1u);
                                                let _e4564_ = (_e4563_ < _e109_);
                                                if _e4564_ {
                                                    if _e4564_ {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e4567_ = tile_adj_boundaries.member[_e4563_];
                                                    phi_10075_ = _e4567_;
                                                } else {
                                                    phi_10075_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4569_ = phi_10075_;
                                                phi_10079_ = array<f32, 2>(_e4569_.z, _e4569_.w);
                                            }
                                            let _e4574_ = phi_10079_;
                                            let _e4575_ = (_e111_ & 255u);
                                            let _e4577_ = (_e4575_ >> bitcast<u32>(1i));
                                            let _e4579_ = ((_e4575_ & 1u) != 0u);
                                            if _e4579_ {
                                                let _e4580_ = (_e4577_ & 127u);
                                                if (_e4580_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4580_] = _e4554_.member;
                                                let _e4585_ = (128u + _e4580_);
                                                if (_e4585_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4585_] = _e4554_.member_1_;
                                                let _e4589_ = (256u + _e4580_);
                                                if (_e4589_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4589_] = _e4554_.member_2_;
                                                let _e4593_ = (384u + _e4580_);
                                                if (_e4593_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4593_] = _e4554_.member_3_;
                                                let _e4597_ = (512u + _e4580_);
                                                if (_e4597_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4597_] = _e4554_.member_4_;
                                                let _e4601_ = (640u + _e4580_);
                                                if (_e4601_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4601_] = _e4554_.member_5_;
                                            }
                                            workgroupBarrier();
                                            if _e4579_ {
                                                phi_10224_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                phi_10225_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                            } else {
                                                let _e4604_ = (_e4577_ & 127u);
                                                if (_e4604_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4607_ = scan_scratch[_e4604_];
                                                let _e4608_ = (128u + _e4604_);
                                                if (_e4608_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4611_ = scan_scratch[_e4608_];
                                                let _e4612_ = (256u + _e4604_);
                                                if (_e4612_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4615_ = scan_scratch[_e4612_];
                                                let _e4616_ = (384u + _e4604_);
                                                if (_e4616_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4619_ = scan_scratch[_e4616_];
                                                let _e4620_ = (512u + _e4604_);
                                                if (_e4620_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4623_ = scan_scratch[_e4620_];
                                                let _e4624_ = (640u + _e4604_);
                                                if (_e4624_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4627_ = scan_scratch[_e4624_];
                                                phi_10224_ = type_25_(((_e4554_.member * _e4607_) + (_e4554_.member_1_ * _e4615_)), ((_e4554_.member * _e4611_) + (_e4554_.member_1_ * _e4619_)), ((_e4554_.member_2_ * _e4607_) + (_e4554_.member_3_ * _e4615_)), ((_e4554_.member_2_ * _e4611_) + (_e4554_.member_3_ * _e4619_)), (((_e4554_.member * _e4623_) + (_e4554_.member_1_ * _e4627_)) + _e4554_.member_4_), (((_e4554_.member_2_ * _e4623_) + (_e4554_.member_3_ * _e4627_)) + _e4554_.member_5_));
                                                phi_10225_ = type_25_(_e4607_, _e4611_, _e4615_, _e4619_, _e4623_, _e4627_);
                                            }
                                            let _e4657_ = phi_10224_;
                                            let _e4659_ = phi_10225_;
                                            workgroupBarrier();
                                            if _e4579_ {
                                            } else {
                                                let _e4660_ = (_e4577_ & 127u);
                                                if (_e4660_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4660_] = _e4657_.member;
                                                let _e4665_ = (128u + _e4660_);
                                                if (_e4665_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4665_] = _e4657_.member_1_;
                                                let _e4669_ = (256u + _e4660_);
                                                if (_e4669_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4669_] = _e4657_.member_2_;
                                                let _e4673_ = (384u + _e4660_);
                                                if (_e4673_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4673_] = _e4657_.member_3_;
                                                let _e4677_ = (512u + _e4660_);
                                                if (_e4677_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4677_] = _e4657_.member_4_;
                                                let _e4681_ = (640u + _e4660_);
                                                if (_e4681_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4681_] = _e4657_.member_5_;
                                            }
                                            workgroupBarrier();
                                            let _e4684_ = (_e4575_ < 128u);
                                            if _e4684_ {
                                                let _e4685_ = (_e4575_ & 127u);
                                                if (_e4685_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4688_ = scan_scratch[_e4685_];
                                                let _e4689_ = (128u + _e4685_);
                                                if (_e4689_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4692_ = scan_scratch[_e4689_];
                                                let _e4693_ = (256u + _e4685_);
                                                if (_e4693_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4696_ = scan_scratch[_e4693_];
                                                let _e4697_ = (384u + _e4685_);
                                                if (_e4697_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4700_ = scan_scratch[_e4697_];
                                                let _e4701_ = (512u + _e4685_);
                                                if (_e4701_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4704_ = scan_scratch[_e4701_];
                                                let _e4705_ = (640u + _e4685_);
                                                if (_e4705_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4708_ = scan_scratch[_e4705_];
                                                phi_10331_ = type_25_(_e4688_, _e4692_, _e4696_, _e4700_, _e4704_, _e4708_);
                                            } else {
                                                phi_10331_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4711_ = phi_10331_;
                                            phi_10333_ = 1u;
                                            phi_10336_ = _e4711_;
                                            loop {
                                                let _e4713_ = phi_10333_;
                                                let _e4715_ = phi_10336_;
                                                let _e4716_ = (_e4713_ < 128u);
                                                if _e4716_ {
                                                    if _e4684_ {
                                                        let _e4717_ = (_e4575_ + _e4713_);
                                                        let _e4718_ = (_e4717_ < 128u);
                                                        if _e4718_ {
                                                            let _e4719_ = (_e4717_ & 127u);
                                                            if (_e4719_ < 1024u) {
                                                            } else {
                                                                phi_19885_ = true;
                                                                break;
                                                            }
                                                            let _e4722_ = scan_scratch[_e4719_];
                                                            let _e4723_ = (128u + _e4719_);
                                                            if (_e4723_ < 1024u) {
                                                            } else {
                                                                phi_19885_ = true;
                                                                break;
                                                            }
                                                            let _e4726_ = scan_scratch[_e4723_];
                                                            let _e4727_ = (256u + _e4719_);
                                                            if (_e4727_ < 1024u) {
                                                            } else {
                                                                phi_19885_ = true;
                                                                break;
                                                            }
                                                            let _e4730_ = scan_scratch[_e4727_];
                                                            let _e4731_ = (384u + _e4719_);
                                                            if (_e4731_ < 1024u) {
                                                            } else {
                                                                phi_19885_ = true;
                                                                break;
                                                            }
                                                            let _e4734_ = scan_scratch[_e4731_];
                                                            let _e4735_ = (512u + _e4719_);
                                                            if (_e4735_ < 1024u) {
                                                            } else {
                                                                phi_19885_ = true;
                                                                break;
                                                            }
                                                            let _e4738_ = scan_scratch[_e4735_];
                                                            let _e4739_ = (640u + _e4719_);
                                                            if (_e4739_ < 1024u) {
                                                            } else {
                                                                phi_19885_ = true;
                                                                break;
                                                            }
                                                            let _e4742_ = scan_scratch[_e4739_];
                                                            phi_10437_ = type_25_(((_e4715_.member * _e4722_) + (_e4715_.member_1_ * _e4730_)), ((_e4715_.member * _e4726_) + (_e4715_.member_1_ * _e4734_)), ((_e4715_.member_2_ * _e4722_) + (_e4715_.member_3_ * _e4730_)), ((_e4715_.member_2_ * _e4726_) + (_e4715_.member_3_ * _e4734_)), (((_e4715_.member * _e4738_) + (_e4715_.member_1_ * _e4742_)) + _e4715_.member_4_), (((_e4715_.member_2_ * _e4738_) + (_e4715_.member_3_ * _e4742_)) + _e4715_.member_5_));
                                                        } else {
                                                            phi_10437_ = type_25_();
                                                        }
                                                        let _e4771_ = phi_10437_;
                                                        phi_10439_ = _e4771_;
                                                        phi_10440_ = select(true, false, _e4718_);
                                                    } else {
                                                        phi_10439_ = type_25_();
                                                        phi_10440_ = true;
                                                    }
                                                    let _e4774_ = phi_10439_;
                                                    let _e4776_ = phi_10440_;
                                                    if _e4776_ {
                                                        phi_10444_ = _e4715_;
                                                    } else {
                                                        phi_10444_ = _e4774_;
                                                    }
                                                    let _e4778_ = phi_10444_;
                                                    workgroupBarrier();
                                                    if _e4684_ {
                                                        let _e4779_ = (_e4575_ & 127u);
                                                        if (_e4779_ < 1024u) {
                                                        } else {
                                                            phi_19885_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4779_] = _e4778_.member;
                                                        let _e4784_ = (128u + _e4779_);
                                                        if (_e4784_ < 1024u) {
                                                        } else {
                                                            phi_19885_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4784_] = _e4778_.member_1_;
                                                        let _e4788_ = (256u + _e4779_);
                                                        if (_e4788_ < 1024u) {
                                                        } else {
                                                            phi_19885_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4788_] = _e4778_.member_2_;
                                                        let _e4792_ = (384u + _e4779_);
                                                        if (_e4792_ < 1024u) {
                                                        } else {
                                                            phi_19885_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4792_] = _e4778_.member_3_;
                                                        let _e4796_ = (512u + _e4779_);
                                                        if (_e4796_ < 1024u) {
                                                        } else {
                                                            phi_19885_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4796_] = _e4778_.member_4_;
                                                        let _e4800_ = (640u + _e4779_);
                                                        if (_e4800_ < 1024u) {
                                                        } else {
                                                            phi_19885_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4800_] = _e4778_.member_5_;
                                                        phi_10497_ = _e4778_;
                                                    } else {
                                                        phi_10497_ = _e4715_;
                                                    }
                                                    let _e4804_ = phi_10497_;
                                                    workgroupBarrier();
                                                    phi_10334_ = (_e4713_ << bitcast<u32>(1i));
                                                    phi_10337_ = _e4804_;
                                                } else {
                                                    phi_10334_ = u32();
                                                    phi_10337_ = type_25_();
                                                }
                                                let _e4808_ = phi_10334_;
                                                let _e4810_ = phi_10337_;
                                                phi_10333_ = _e4808_;
                                                phi_10336_ = _e4810_;
                                                phi_19885_ = _e4159_;
                                                if !(_e4716_) {
                                                    break;
                                                }
                                            }
                                            let _e4813_ = phi_19885_;
                                            phi_20296_ = _e4813_;
                                            if _e4813_ {
                                                break;
                                            }
                                            let _e4814_ = (_e4577_ + 1u);
                                            let _e4815_ = (_e4814_ < 128u);
                                            if _e4815_ {
                                                let _e4816_ = (_e4814_ & 127u);
                                                if (_e4816_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4819_ = scan_scratch[_e4816_];
                                                let _e4820_ = (128u + _e4816_);
                                                if (_e4820_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4823_ = scan_scratch[_e4820_];
                                                let _e4824_ = (256u + _e4816_);
                                                if (_e4824_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4827_ = scan_scratch[_e4824_];
                                                let _e4828_ = (384u + _e4816_);
                                                if (_e4828_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4831_ = scan_scratch[_e4828_];
                                                let _e4832_ = (512u + _e4816_);
                                                if (_e4832_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4835_ = scan_scratch[_e4832_];
                                                let _e4836_ = (640u + _e4816_);
                                                if (_e4836_ < 1024u) {
                                                } else {
                                                    phi_20296_ = true;
                                                    break;
                                                }
                                                let _e4839_ = scan_scratch[_e4836_];
                                                phi_10555_ = type_25_(_e4819_, _e4823_, _e4827_, _e4831_, _e4835_, _e4839_);
                                            } else {
                                                phi_10555_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4842_ = phi_10555_;
                                            if _e4579_ {
                                                phi_10606_ = _e4842_;
                                            } else {
                                                phi_10606_ = type_25_(((_e4659_.member * _e4842_.member) + (_e4659_.member_1_ * _e4842_.member_2_)), ((_e4659_.member * _e4842_.member_1_) + (_e4659_.member_1_ * _e4842_.member_3_)), ((_e4659_.member_2_ * _e4842_.member) + (_e4659_.member_3_ * _e4842_.member_2_)), ((_e4659_.member_2_ * _e4842_.member_1_) + (_e4659_.member_3_ * _e4842_.member_3_)), (((_e4659_.member * _e4842_.member_4_) + (_e4659_.member_1_ * _e4842_.member_5_)) + _e4659_.member_4_), (((_e4659_.member_2_ * _e4842_.member_4_) + (_e4659_.member_3_ * _e4842_.member_5_)) + _e4659_.member_5_));
                                            }
                                            let _e4877_ = phi_10606_;
                                            let _e4879_ = scan_scratch[0];
                                            let _e4881_ = scan_scratch[128];
                                            let _e4883_ = scan_scratch[256];
                                            let _e4885_ = scan_scratch[384];
                                            let _e4887_ = scan_scratch[512];
                                            let _e4889_ = scan_scratch[640];
                                            workgroupBarrier();
                                            if _e4562_ {
                                                if (_e111_ == 0u) {
                                                    let _e5281_ = (_e4561_ < _e109_);
                                                    if _e5281_ {
                                                        if _e5281_ {
                                                        } else {
                                                            phi_20296_ = true;
                                                            break;
                                                        }
                                                        tile_adj_boundaries.member[_e4561_] = vec4<f32>(_e4879_, _e4881_, _e4883_, _e4885_);
                                                    }
                                                    let _e5284_ = (_e4561_ + 1u);
                                                    let _e5286_ = (_e5284_ < _e109_);
                                                    if _e5286_ {
                                                        if _e5286_ {
                                                        } else {
                                                            phi_20296_ = true;
                                                            break;
                                                        }
                                                        tile_adj_boundaries.member[_e5284_] = vec4<f32>(_e4887_, _e4889_, 0f, 0f);
                                                    }
                                                }
                                                phi_10997_ = _e4163_;
                                                phi_10998_ = _e4167_;
                                                phi_10999_ = _e4171_;
                                                phi_11000_ = _e4173_;
                                                phi_11001_ = _e4175_;
                                                phi_11002_ = _e4177_;
                                                phi_11003_ = _e4179_;
                                                phi_11004_ = _e4181_;
                                            } else {
                                                if _e294_ {
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10717_ = _e726_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10717_ = _e726_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10717_ = _e726_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10717_ = _e726_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4912_ = phi_10717_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            let _e4921_ = local_28_;
                                                            phi_10728_ = _e4921_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            let _e4918_ = local_27_;
                                                            phi_10728_ = _e4918_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            let _e4915_ = local_26_;
                                                            phi_10728_ = _e4915_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            let _e4924_ = local_29_;
                                                            phi_10728_ = _e4924_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4927_ = phi_10728_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            let _e4936_ = local_32_;
                                                            phi_10739_ = _e4936_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            let _e4933_ = local_31_;
                                                            phi_10739_ = _e4933_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            let _e4930_ = local_30_;
                                                            phi_10739_ = _e4930_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            let _e4939_ = local_33_;
                                                            phi_10739_ = _e4939_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4942_ = phi_10739_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10750_ = _e4139_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10750_ = _e4139_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10750_ = _e4139_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10750_ = _e4139_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4949_ = phi_10750_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10761_ = _e4137_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10761_ = _e4137_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10761_ = _e4137_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10761_ = _e4137_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4956_ = phi_10761_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10772_ = _e4157_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10772_ = _e4157_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10772_ = _e4157_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10772_ = _e4157_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4963_ = phi_10772_;
                                                    let _e4964_ = (_e4912_ - _e4942_);
                                                    let _e4971_ = ((_e4956_ - (_e4498_ * _e4963_)) + (2f * (((_e4877_.member * _e4574_[0]) + (_e4877_.member_1_ * _e4574_[1])) + _e4877_.member_4_)));
                                                    let _e4974_ = ((_e4949_ - _e4963_) + (2f * (((_e4877_.member_2_ * _e4574_[0]) + (_e4877_.member_3_ * _e4574_[1])) + _e4877_.member_5_)));
                                                    let _e4978_ = (_e4963_ + ((_e4513_ * _e4971_) + (_e4514_ * _e4974_)));
                                                    let _e4983_ = (_e4964_ * _e4974_);
                                                    let _e4985_ = (((_e4964_ * _e4971_) + (_e4927_ * _e4974_)) + (_e4466_ * _e4983_));
                                                    let _e4987_ = ((_e4927_ * _e4971_) + (_e4466_ * _e4985_));
                                                    let _e4989_ = -((_e4512_ * _e4512_));
                                                    let _e5003_ = select(0f, (((_e4513_ * _e4983_) + (_e4512_ * _e4985_)) + ((_e4989_ * ((2f * _e4466_) + _e4498_)) * _e4987_)), _e4442_);
                                                    let _e5004_ = (_e5003_ * _e4437_);
                                                    let _e5005_ = select(0f, ((-(((_e4512_ * _e4927_) + (_e4513_ * _e4964_))) * _e4963_) + ((_e4989_ * _e4466_) * _e4987_)), _e4474_);
                                                    if _e285_ {
                                                        if _e4413_ {
                                                            phi_10830_ = ((_e5003_ * _e4438_) * 0.6931472f);
                                                        } else {
                                                            phi_10830_ = 0f;
                                                        }
                                                        let _e5010_ = phi_10830_;
                                                        if _e4467_ {
                                                            phi_10835_ = (_e5005_ * _e4340_);
                                                        } else {
                                                            phi_10835_ = 0f;
                                                        }
                                                        let _e5013_ = phi_10835_;
                                                        phi_10844_ = type_22_(_e4978_, ((_e5010_ * _e4278_) + _e5013_), (_e5010_ * _e4309_), _e5004_, _e5005_, (_e5010_ * _e4382_), (_e5010_ * _e4406_), (_e5005_ * _e4468_));
                                                    } else {
                                                        phi_10844_ = type_22_(_e4978_, 0f, 0f, _e5004_, _e5005_, 0f, 0f, 0f);
                                                    }
                                                    let _e5022_ = phi_10844_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10864_ = vec4<f32>((_e4171_.x + _e5022_.member), _e4171_.y, _e4171_.z, _e4171_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10864_ = vec4<f32>(_e4171_.x, (_e4171_.y + _e5022_.member), _e4171_.z, _e4171_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10864_ = vec4<f32>(_e4171_.x, _e4171_.y, (_e4171_.z + _e5022_.member), _e4171_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10864_ = vec4<f32>(_e4171_.x, _e4171_.y, _e4171_.z, (_e4171_.w + _e5022_.member));
                                                            break;
                                                        }
                                                    }
                                                    let _e5054_ = phi_10864_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10876_ = vec4<f32>(_e5022_.member_1_, _e4167_.y, _e4167_.z, _e4167_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10876_ = vec4<f32>(_e4167_.x, _e5022_.member_1_, _e4167_.z, _e4167_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10876_ = vec4<f32>(_e4167_.x, _e4167_.y, _e5022_.member_1_, _e4167_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10876_ = vec4<f32>(_e4167_.x, _e4167_.y, _e4167_.z, _e5022_.member_1_);
                                                            break;
                                                        }
                                                    }
                                                    let _e5078_ = phi_10876_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10888_ = vec4<f32>(_e5022_.member_2_, _e4163_.y, _e4163_.z, _e4163_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10888_ = vec4<f32>(_e4163_.x, _e5022_.member_2_, _e4163_.z, _e4163_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10888_ = vec4<f32>(_e4163_.x, _e4163_.y, _e5022_.member_2_, _e4163_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10888_ = vec4<f32>(_e4163_.x, _e4163_.y, _e4163_.z, _e5022_.member_2_);
                                                            break;
                                                        }
                                                    }
                                                    let _e5102_ = phi_10888_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10908_ = vec4<f32>((_e4181_.x + _e5022_.member_3_), _e4181_.y, _e4181_.z, _e4181_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10908_ = vec4<f32>(_e4181_.x, (_e4181_.y + _e5022_.member_3_), _e4181_.z, _e4181_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10908_ = vec4<f32>(_e4181_.x, _e4181_.y, (_e4181_.z + _e5022_.member_3_), _e4181_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10908_ = vec4<f32>(_e4181_.x, _e4181_.y, _e4181_.z, (_e4181_.w + _e5022_.member_3_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5134_ = phi_10908_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10928_ = vec4<f32>((_e4179_.x + _e5022_.member_4_), _e4179_.y, _e4179_.z, _e4179_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10928_ = vec4<f32>(_e4179_.x, (_e4179_.y + _e5022_.member_4_), _e4179_.z, _e4179_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10928_ = vec4<f32>(_e4179_.x, _e4179_.y, (_e4179_.z + _e5022_.member_4_), _e4179_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10928_ = vec4<f32>(_e4179_.x, _e4179_.y, _e4179_.z, (_e4179_.w + _e5022_.member_4_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5166_ = phi_10928_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10948_ = vec4<f32>((_e4177_.x + _e5022_.member_5_), _e4177_.y, _e4177_.z, _e4177_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10948_ = vec4<f32>(_e4177_.x, (_e4177_.y + _e5022_.member_5_), _e4177_.z, _e4177_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10948_ = vec4<f32>(_e4177_.x, _e4177_.y, (_e4177_.z + _e5022_.member_5_), _e4177_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10948_ = vec4<f32>(_e4177_.x, _e4177_.y, _e4177_.z, (_e4177_.w + _e5022_.member_5_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5198_ = phi_10948_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10968_ = vec4<f32>((_e4175_.x + _e5022_.member_6_), _e4175_.y, _e4175_.z, _e4175_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10968_ = vec4<f32>(_e4175_.x, (_e4175_.y + _e5022_.member_6_), _e4175_.z, _e4175_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10968_ = vec4<f32>(_e4175_.x, _e4175_.y, (_e4175_.z + _e5022_.member_6_), _e4175_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10968_ = vec4<f32>(_e4175_.x, _e4175_.y, _e4175_.z, (_e4175_.w + _e5022_.member_6_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5230_ = phi_10968_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_10988_ = vec4<f32>((_e4173_.x + _e5022_.member_7_), _e4173_.y, _e4173_.z, _e4173_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10988_ = vec4<f32>(_e4173_.x, (_e4173_.y + _e5022_.member_7_), _e4173_.z, _e4173_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10988_ = vec4<f32>(_e4173_.x, _e4173_.y, (_e4173_.z + _e5022_.member_7_), _e4173_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10988_ = vec4<f32>(_e4173_.x, _e4173_.y, _e4173_.z, (_e4173_.w + _e5022_.member_7_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5262_ = phi_10988_;
                                                    phi_10989_ = _e5102_;
                                                    phi_10990_ = _e5078_;
                                                    phi_10991_ = _e5054_;
                                                    phi_10992_ = _e5262_;
                                                    phi_10993_ = _e5230_;
                                                    phi_10994_ = _e5198_;
                                                    phi_10995_ = _e5166_;
                                                    phi_10996_ = _e5134_;
                                                } else {
                                                    phi_10989_ = _e4163_;
                                                    phi_10990_ = _e4167_;
                                                    phi_10991_ = _e4171_;
                                                    phi_10992_ = _e4173_;
                                                    phi_10993_ = _e4175_;
                                                    phi_10994_ = _e4177_;
                                                    phi_10995_ = _e4179_;
                                                    phi_10996_ = _e4181_;
                                                }
                                                let _e5264_ = phi_10989_;
                                                let _e5266_ = phi_10990_;
                                                let _e5268_ = phi_10991_;
                                                let _e5270_ = phi_10992_;
                                                let _e5272_ = phi_10993_;
                                                let _e5274_ = phi_10994_;
                                                let _e5276_ = phi_10995_;
                                                let _e5278_ = phi_10996_;
                                                phi_10997_ = _e5264_;
                                                phi_10998_ = _e5266_;
                                                phi_10999_ = _e5268_;
                                                phi_11000_ = _e5270_;
                                                phi_11001_ = _e5272_;
                                                phi_11002_ = _e5274_;
                                                phi_11003_ = _e5276_;
                                                phi_11004_ = _e5278_;
                                            }
                                            let _e5290_ = phi_10997_;
                                            let _e5292_ = phi_10998_;
                                            let _e5294_ = phi_10999_;
                                            let _e5296_ = phi_11000_;
                                            let _e5298_ = phi_11001_;
                                            let _e5300_ = phi_11002_;
                                            let _e5302_ = phi_11003_;
                                            let _e5304_ = phi_11004_;
                                            if _e137_ {
                                                phi_20298_ = _e4813_;
                                                phi_12626_ = _e4161_;
                                                phi_12627_ = _e4165_;
                                                phi_12628_ = _e4169_;
                                                phi_12629_ = _e5296_;
                                                phi_12630_ = _e5298_;
                                                phi_12631_ = _e5300_;
                                                phi_12632_ = _e5302_;
                                                phi_12633_ = _e5304_;
                                            } else {
                                                if _e285_ {
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_11021_ = _e802_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11021_ = _e802_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11021_ = _e802_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11021_ = _e802_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5311_ = phi_11021_;
                                                    phi_11022_ = _e5311_;
                                                } else {
                                                    phi_11022_ = 0f;
                                                }
                                                let _e5313_ = phi_11022_;
                                                if _e285_ {
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_11036_ = _e800_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11036_ = _e800_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11036_ = _e800_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11036_ = _e800_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5320_ = phi_11036_;
                                                    phi_11037_ = _e5320_;
                                                } else {
                                                    phi_11037_ = 0f;
                                                }
                                                let _e5322_ = phi_11037_;
                                                let _e5323_ = bitcast<u32>(_e5313_);
                                                let _e5324_ = (_e5323_ & 2139095040u);
                                                let _e5325_ = (_e5324_ == 2139095040u);
                                                if _e5325_ {
                                                    if ((_e5323_ & 2147483647u) > 2139095040u) {
                                                        phi_11104_ = 0f;
                                                    } else {
                                                        if ((_e5323_ & 2147483648u) == 0u) {
                                                            phi_11103_ = 64f;
                                                        } else {
                                                            phi_11103_ = -64f;
                                                        }
                                                        let _e5342_ = phi_11103_;
                                                        phi_11104_ = _e5342_;
                                                    }
                                                    let _e5344_ = phi_11104_;
                                                    phi_11163_ = _e5344_;
                                                } else {
                                                    if (_e5313_ < -64f) {
                                                        phi_11162_ = -64f;
                                                    } else {
                                                        if (_e5313_ > 64f) {
                                                            phi_11161_ = 64f;
                                                        } else {
                                                            if _e5325_ {
                                                                phi_11155_ = true;
                                                            } else {
                                                                phi_11155_ = (_e5324_ == 0u);
                                                            }
                                                            let _e5330_ = phi_11155_;
                                                            phi_11161_ = bitcast<f32>(select(_e5323_, 0u, _e5330_));
                                                        }
                                                        let _e5334_ = phi_11161_;
                                                        phi_11162_ = _e5334_;
                                                    }
                                                    let _e5336_ = phi_11162_;
                                                    phi_11163_ = _e5336_;
                                                }
                                                let _e5346_ = phi_11163_;
                                                let _e5347_ = bitcast<u32>(_e5322_);
                                                let _e5348_ = (_e5347_ & 2139095040u);
                                                let _e5349_ = (_e5348_ == 2139095040u);
                                                if _e5349_ {
                                                    if ((_e5347_ & 2147483647u) > 2139095040u) {
                                                        phi_11230_ = 0f;
                                                    } else {
                                                        if ((_e5347_ & 2147483648u) == 0u) {
                                                            phi_11229_ = 64f;
                                                        } else {
                                                            phi_11229_ = -64f;
                                                        }
                                                        let _e5366_ = phi_11229_;
                                                        phi_11230_ = _e5366_;
                                                    }
                                                    let _e5368_ = phi_11230_;
                                                    phi_11289_ = _e5368_;
                                                } else {
                                                    if (_e5322_ < -64f) {
                                                        phi_11288_ = -64f;
                                                    } else {
                                                        if (_e5322_ > 64f) {
                                                            phi_11287_ = 64f;
                                                        } else {
                                                            if _e5349_ {
                                                                phi_11281_ = true;
                                                            } else {
                                                                phi_11281_ = (_e5348_ == 0u);
                                                            }
                                                            let _e5354_ = phi_11281_;
                                                            phi_11287_ = bitcast<f32>(select(_e5347_, 0u, _e5354_));
                                                        }
                                                        let _e5358_ = phi_11287_;
                                                        phi_11288_ = _e5358_;
                                                    }
                                                    let _e5360_ = phi_11288_;
                                                    phi_11289_ = _e5360_;
                                                }
                                                let _e5370_ = phi_11289_;
                                                let _e5373_ = ((_e4278_ * _e5346_) + (_e4309_ * _e5370_));
                                                let _e5374_ = (_e5373_ >= -5f);
                                                if _e5374_ {
                                                    phi_11298_ = (_e5373_ <= 5f);
                                                } else {
                                                    phi_11298_ = false;
                                                }
                                                let _e5377_ = phi_11298_;
                                                let _e5378_ = select(-5f, _e5373_, _e5374_);
                                                let _e5380_ = select(5f, _e5378_, (_e5378_ <= 5f));
                                                let _e5382_ = bitcast<u32>((_e5380_ + 12582912f));
                                                let _e5386_ = (_e5380_ - f32((bitcast<i32>(_e5382_) - 1262485504i)));
                                                let _e5401_ = (bitcast<f32>(((_e5382_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e5386_)) * _e5386_)) * _e5386_)) * _e5386_)) * _e5386_)));
                                                let _e5402_ = (_e4216_ * _e5401_);
                                                if (_e5402_ >= 0.00001f) {
                                                    phi_11335_ = (_e5402_ <= 64f);
                                                } else {
                                                    phi_11335_ = false;
                                                }
                                                let _e5406_ = phi_11335_;
                                                let _e5407_ = bitcast<u32>(_e5402_);
                                                let _e5408_ = (_e5407_ & 2139095040u);
                                                let _e5409_ = (_e5408_ == 2139095040u);
                                                if _e5409_ {
                                                    if ((_e5407_ & 2147483647u) > 2139095040u) {
                                                        phi_11401_ = 0.00001f;
                                                    } else {
                                                        if ((_e5407_ & 2147483648u) == 0u) {
                                                            phi_11400_ = 64f;
                                                        } else {
                                                            phi_11400_ = 0.00001f;
                                                        }
                                                        let _e5426_ = phi_11400_;
                                                        phi_11401_ = _e5426_;
                                                    }
                                                    let _e5428_ = phi_11401_;
                                                    phi_11460_ = _e5428_;
                                                } else {
                                                    if (_e5402_ < 0.00001f) {
                                                        phi_11459_ = 0.00001f;
                                                    } else {
                                                        if (_e5402_ > 64f) {
                                                            phi_11458_ = 64f;
                                                        } else {
                                                            if _e5409_ {
                                                                phi_11452_ = true;
                                                            } else {
                                                                phi_11452_ = (_e5408_ == 0u);
                                                            }
                                                            let _e5414_ = phi_11452_;
                                                            phi_11458_ = bitcast<f32>(select(_e5407_, 0u, _e5414_));
                                                        }
                                                        let _e5418_ = phi_11458_;
                                                        phi_11459_ = _e5418_;
                                                    }
                                                    let _e5420_ = phi_11459_;
                                                    phi_11460_ = _e5420_;
                                                }
                                                let _e5430_ = phi_11460_;
                                                let _e5431_ = (_e5346_ > 0f);
                                                let _e5432_ = select(0f, _e5346_, _e5431_);
                                                let _e5434_ = (_e4247_ + (_e4340_ * _e5432_));
                                                if (_e5434_ >= 0f) {
                                                    phi_11473_ = (_e5434_ <= 64f);
                                                } else {
                                                    phi_11473_ = false;
                                                }
                                                let _e5438_ = phi_11473_;
                                                let _e5439_ = bitcast<u32>(_e5434_);
                                                let _e5440_ = (_e5439_ & 2139095040u);
                                                let _e5441_ = (_e5440_ == 2139095040u);
                                                if _e5441_ {
                                                    if ((_e5439_ & 2147483647u) > 2139095040u) {
                                                        phi_11539_ = 0f;
                                                    } else {
                                                        if ((_e5439_ & 2147483648u) == 0u) {
                                                            phi_11538_ = 64f;
                                                        } else {
                                                            phi_11538_ = 0f;
                                                        }
                                                        let _e5458_ = phi_11538_;
                                                        phi_11539_ = _e5458_;
                                                    }
                                                    let _e5460_ = phi_11539_;
                                                    phi_11598_ = _e5460_;
                                                } else {
                                                    if (_e5434_ < 0f) {
                                                        phi_11597_ = 0f;
                                                    } else {
                                                        if (_e5434_ > 64f) {
                                                            phi_11596_ = 64f;
                                                        } else {
                                                            if _e5441_ {
                                                                phi_11590_ = true;
                                                            } else {
                                                                phi_11590_ = (_e5440_ == 0u);
                                                            }
                                                            let _e5446_ = phi_11590_;
                                                            phi_11596_ = bitcast<f32>(select(_e5439_, 0u, _e5446_));
                                                        }
                                                        let _e5450_ = phi_11596_;
                                                        phi_11597_ = _e5450_;
                                                    }
                                                    let _e5452_ = phi_11597_;
                                                    phi_11598_ = _e5452_;
                                                }
                                                let _e5462_ = phi_11598_;
                                                let _e5465_ = (1f + (_e5430_ * (_e5430_ + _e5462_)));
                                                let _e5468_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5465_)));
                                                let _e5472_ = (_e5468_ + (_e5468_ * (1f - (_e5465_ * _e5468_))));
                                                let _e5476_ = (_e5472_ + (_e5472_ * (1f - (_e5465_ * _e5472_))));
                                                let _e5477_ = (_e5430_ * _e5476_);
                                                let _e5478_ = (_e5430_ * _e5477_);
                                                if _e294_ {
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_11628_ = _e4135_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11628_ = _e4135_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11628_ = _e4135_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11628_ = _e4135_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5485_ = phi_11628_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_11639_ = _e4133_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11639_ = _e4133_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11639_ = _e4133_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11639_ = _e4133_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5492_ = phi_11639_;
                                                    switch bitcast<i32>(_e4185_) {
                                                        case 0: {
                                                            phi_11650_ = _e4155_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11650_ = _e4155_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11650_ = _e4155_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11650_ = _e4155_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5499_ = phi_11650_;
                                                    let _e5500_ = (_e5477_ + _e5477_);
                                                    let _e5503_ = (_e5492_ - (_e5462_ * _e5499_));
                                                    let _e5504_ = (_e5485_ - _e5499_);
                                                    phi_11669_ = type_25_(((_e5476_ + _e5476_) - 1f), _e5500_, -(_e5500_), (1f - (_e5478_ + _e5478_)), ((_e5476_ * _e5503_) + (_e5477_ * _e5504_)), (_e5504_ - ((_e5477_ * _e5503_) + (_e5478_ * _e5504_))));
                                                } else {
                                                    phi_11669_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5518_ = phi_11669_;
                                                let _e5521_ = (_e4559_ + ((4u + _e4183_) * 2u));
                                                if _e4562_ {
                                                    phi_11700_ = array<f32, 2>(0f, 0f);
                                                } else {
                                                    let _e5522_ = (_e5521_ + 1u);
                                                    let _e5523_ = (_e5522_ < _e109_);
                                                    if _e5523_ {
                                                        if _e5523_ {
                                                        } else {
                                                            phi_20296_ = true;
                                                            break;
                                                        }
                                                        let _e5526_ = tile_adj_boundaries.member[_e5522_];
                                                        phi_11696_ = _e5526_;
                                                    } else {
                                                        phi_11696_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e5528_ = phi_11696_;
                                                    phi_11700_ = array<f32, 2>(_e5528_.z, _e5528_.w);
                                                }
                                                let _e5533_ = phi_11700_;
                                                if _e4579_ {
                                                    let _e5534_ = (_e4577_ & 127u);
                                                    if (_e5534_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5534_] = _e5518_.member;
                                                    let _e5539_ = (128u + _e5534_);
                                                    if (_e5539_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5539_] = _e5518_.member_1_;
                                                    let _e5543_ = (256u + _e5534_);
                                                    if (_e5543_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5543_] = _e5518_.member_2_;
                                                    let _e5547_ = (384u + _e5534_);
                                                    if (_e5547_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5547_] = _e5518_.member_3_;
                                                    let _e5551_ = (512u + _e5534_);
                                                    if (_e5551_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5551_] = _e5518_.member_4_;
                                                    let _e5555_ = (640u + _e5534_);
                                                    if (_e5555_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5555_] = _e5518_.member_5_;
                                                }
                                                workgroupBarrier();
                                                if _e4579_ {
                                                    phi_11845_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    phi_11846_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                } else {
                                                    let _e5558_ = (_e4577_ & 127u);
                                                    if (_e5558_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5561_ = scan_scratch[_e5558_];
                                                    let _e5562_ = (128u + _e5558_);
                                                    if (_e5562_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5565_ = scan_scratch[_e5562_];
                                                    let _e5566_ = (256u + _e5558_);
                                                    if (_e5566_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5569_ = scan_scratch[_e5566_];
                                                    let _e5570_ = (384u + _e5558_);
                                                    if (_e5570_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5573_ = scan_scratch[_e5570_];
                                                    let _e5574_ = (512u + _e5558_);
                                                    if (_e5574_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5577_ = scan_scratch[_e5574_];
                                                    let _e5578_ = (640u + _e5558_);
                                                    if (_e5578_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5581_ = scan_scratch[_e5578_];
                                                    phi_11845_ = type_25_(((_e5518_.member * _e5561_) + (_e5518_.member_1_ * _e5569_)), ((_e5518_.member * _e5565_) + (_e5518_.member_1_ * _e5573_)), ((_e5518_.member_2_ * _e5561_) + (_e5518_.member_3_ * _e5569_)), ((_e5518_.member_2_ * _e5565_) + (_e5518_.member_3_ * _e5573_)), (((_e5518_.member * _e5577_) + (_e5518_.member_1_ * _e5581_)) + _e5518_.member_4_), (((_e5518_.member_2_ * _e5577_) + (_e5518_.member_3_ * _e5581_)) + _e5518_.member_5_));
                                                    phi_11846_ = type_25_(_e5561_, _e5565_, _e5569_, _e5573_, _e5577_, _e5581_);
                                                }
                                                let _e5611_ = phi_11845_;
                                                let _e5613_ = phi_11846_;
                                                workgroupBarrier();
                                                if _e4579_ {
                                                } else {
                                                    let _e5614_ = (_e4577_ & 127u);
                                                    if (_e5614_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5614_] = _e5611_.member;
                                                    let _e5619_ = (128u + _e5614_);
                                                    if (_e5619_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5619_] = _e5611_.member_1_;
                                                    let _e5623_ = (256u + _e5614_);
                                                    if (_e5623_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5623_] = _e5611_.member_2_;
                                                    let _e5627_ = (384u + _e5614_);
                                                    if (_e5627_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5627_] = _e5611_.member_3_;
                                                    let _e5631_ = (512u + _e5614_);
                                                    if (_e5631_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5631_] = _e5611_.member_4_;
                                                    let _e5635_ = (640u + _e5614_);
                                                    if (_e5635_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5635_] = _e5611_.member_5_;
                                                }
                                                workgroupBarrier();
                                                if _e4684_ {
                                                    let _e5638_ = (_e4575_ & 127u);
                                                    if (_e5638_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5641_ = scan_scratch[_e5638_];
                                                    let _e5642_ = (128u + _e5638_);
                                                    if (_e5642_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5645_ = scan_scratch[_e5642_];
                                                    let _e5646_ = (256u + _e5638_);
                                                    if (_e5646_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5649_ = scan_scratch[_e5646_];
                                                    let _e5650_ = (384u + _e5638_);
                                                    if (_e5650_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5653_ = scan_scratch[_e5650_];
                                                    let _e5654_ = (512u + _e5638_);
                                                    if (_e5654_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5657_ = scan_scratch[_e5654_];
                                                    let _e5658_ = (640u + _e5638_);
                                                    if (_e5658_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5661_ = scan_scratch[_e5658_];
                                                    phi_11952_ = type_25_(_e5641_, _e5645_, _e5649_, _e5653_, _e5657_, _e5661_);
                                                } else {
                                                    phi_11952_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5664_ = phi_11952_;
                                                phi_11954_ = 1u;
                                                phi_11957_ = _e5664_;
                                                loop {
                                                    let _e5666_ = phi_11954_;
                                                    let _e5668_ = phi_11957_;
                                                    let _e5669_ = (_e5666_ < 128u);
                                                    if _e5669_ {
                                                        if _e4684_ {
                                                            let _e5670_ = (_e4575_ + _e5666_);
                                                            let _e5671_ = (_e5670_ < 128u);
                                                            if _e5671_ {
                                                                let _e5672_ = (_e5670_ & 127u);
                                                                if (_e5672_ < 1024u) {
                                                                } else {
                                                                    phi_20175_ = true;
                                                                    break;
                                                                }
                                                                let _e5675_ = scan_scratch[_e5672_];
                                                                let _e5676_ = (128u + _e5672_);
                                                                if (_e5676_ < 1024u) {
                                                                } else {
                                                                    phi_20175_ = true;
                                                                    break;
                                                                }
                                                                let _e5679_ = scan_scratch[_e5676_];
                                                                let _e5680_ = (256u + _e5672_);
                                                                if (_e5680_ < 1024u) {
                                                                } else {
                                                                    phi_20175_ = true;
                                                                    break;
                                                                }
                                                                let _e5683_ = scan_scratch[_e5680_];
                                                                let _e5684_ = (384u + _e5672_);
                                                                if (_e5684_ < 1024u) {
                                                                } else {
                                                                    phi_20175_ = true;
                                                                    break;
                                                                }
                                                                let _e5687_ = scan_scratch[_e5684_];
                                                                let _e5688_ = (512u + _e5672_);
                                                                if (_e5688_ < 1024u) {
                                                                } else {
                                                                    phi_20175_ = true;
                                                                    break;
                                                                }
                                                                let _e5691_ = scan_scratch[_e5688_];
                                                                let _e5692_ = (640u + _e5672_);
                                                                if (_e5692_ < 1024u) {
                                                                } else {
                                                                    phi_20175_ = true;
                                                                    break;
                                                                }
                                                                let _e5695_ = scan_scratch[_e5692_];
                                                                phi_12058_ = type_25_(((_e5668_.member * _e5675_) + (_e5668_.member_1_ * _e5683_)), ((_e5668_.member * _e5679_) + (_e5668_.member_1_ * _e5687_)), ((_e5668_.member_2_ * _e5675_) + (_e5668_.member_3_ * _e5683_)), ((_e5668_.member_2_ * _e5679_) + (_e5668_.member_3_ * _e5687_)), (((_e5668_.member * _e5691_) + (_e5668_.member_1_ * _e5695_)) + _e5668_.member_4_), (((_e5668_.member_2_ * _e5691_) + (_e5668_.member_3_ * _e5695_)) + _e5668_.member_5_));
                                                            } else {
                                                                phi_12058_ = type_25_();
                                                            }
                                                            let _e5724_ = phi_12058_;
                                                            phi_12060_ = _e5724_;
                                                            phi_12061_ = select(true, false, _e5671_);
                                                        } else {
                                                            phi_12060_ = type_25_();
                                                            phi_12061_ = true;
                                                        }
                                                        let _e5727_ = phi_12060_;
                                                        let _e5729_ = phi_12061_;
                                                        if _e5729_ {
                                                            phi_12065_ = _e5668_;
                                                        } else {
                                                            phi_12065_ = _e5727_;
                                                        }
                                                        let _e5731_ = phi_12065_;
                                                        workgroupBarrier();
                                                        if _e4684_ {
                                                            let _e5732_ = (_e4575_ & 127u);
                                                            if (_e5732_ < 1024u) {
                                                            } else {
                                                                phi_20175_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5732_] = _e5731_.member;
                                                            let _e5737_ = (128u + _e5732_);
                                                            if (_e5737_ < 1024u) {
                                                            } else {
                                                                phi_20175_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5737_] = _e5731_.member_1_;
                                                            let _e5741_ = (256u + _e5732_);
                                                            if (_e5741_ < 1024u) {
                                                            } else {
                                                                phi_20175_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5741_] = _e5731_.member_2_;
                                                            let _e5745_ = (384u + _e5732_);
                                                            if (_e5745_ < 1024u) {
                                                            } else {
                                                                phi_20175_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5745_] = _e5731_.member_3_;
                                                            let _e5749_ = (512u + _e5732_);
                                                            if (_e5749_ < 1024u) {
                                                            } else {
                                                                phi_20175_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5749_] = _e5731_.member_4_;
                                                            let _e5753_ = (640u + _e5732_);
                                                            if (_e5753_ < 1024u) {
                                                            } else {
                                                                phi_20175_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5753_] = _e5731_.member_5_;
                                                            phi_12118_ = _e5731_;
                                                        } else {
                                                            phi_12118_ = _e5668_;
                                                        }
                                                        let _e5757_ = phi_12118_;
                                                        workgroupBarrier();
                                                        phi_11955_ = (_e5666_ << bitcast<u32>(1i));
                                                        phi_11958_ = _e5757_;
                                                    } else {
                                                        phi_11955_ = u32();
                                                        phi_11958_ = type_25_();
                                                    }
                                                    let _e5761_ = phi_11955_;
                                                    let _e5763_ = phi_11958_;
                                                    phi_11954_ = _e5761_;
                                                    phi_11957_ = _e5763_;
                                                    phi_20175_ = _e4813_;
                                                    if !(_e5669_) {
                                                        break;
                                                    }
                                                }
                                                let _e5766_ = phi_20175_;
                                                phi_20296_ = _e5766_;
                                                if _e5766_ {
                                                    break;
                                                }
                                                if _e4815_ {
                                                    let _e5767_ = (_e4814_ & 127u);
                                                    if (_e5767_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5770_ = scan_scratch[_e5767_];
                                                    let _e5771_ = (128u + _e5767_);
                                                    if (_e5771_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5774_ = scan_scratch[_e5771_];
                                                    let _e5775_ = (256u + _e5767_);
                                                    if (_e5775_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5778_ = scan_scratch[_e5775_];
                                                    let _e5779_ = (384u + _e5767_);
                                                    if (_e5779_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5782_ = scan_scratch[_e5779_];
                                                    let _e5783_ = (512u + _e5767_);
                                                    if (_e5783_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5786_ = scan_scratch[_e5783_];
                                                    let _e5787_ = (640u + _e5767_);
                                                    if (_e5787_ < 1024u) {
                                                    } else {
                                                        phi_20296_ = true;
                                                        break;
                                                    }
                                                    let _e5790_ = scan_scratch[_e5787_];
                                                    phi_12176_ = type_25_(_e5770_, _e5774_, _e5778_, _e5782_, _e5786_, _e5790_);
                                                } else {
                                                    phi_12176_ = type_25_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5793_ = phi_12176_;
                                                if _e4579_ {
                                                    phi_12227_ = _e5793_;
                                                } else {
                                                    phi_12227_ = type_25_(((_e5613_.member * _e5793_.member) + (_e5613_.member_1_ * _e5793_.member_2_)), ((_e5613_.member * _e5793_.member_1_) + (_e5613_.member_1_ * _e5793_.member_3_)), ((_e5613_.member_2_ * _e5793_.member) + (_e5613_.member_3_ * _e5793_.member_2_)), ((_e5613_.member_2_ * _e5793_.member_1_) + (_e5613_.member_3_ * _e5793_.member_3_)), (((_e5613_.member * _e5793_.member_4_) + (_e5613_.member_1_ * _e5793_.member_5_)) + _e5613_.member_4_), (((_e5613_.member_2_ * _e5793_.member_4_) + (_e5613_.member_3_ * _e5793_.member_5_)) + _e5613_.member_5_));
                                                }
                                                let _e5828_ = phi_12227_;
                                                let _e5829_ = scan_scratch[0];
                                                let _e5830_ = scan_scratch[128];
                                                let _e5831_ = scan_scratch[256];
                                                let _e5832_ = scan_scratch[384];
                                                let _e5833_ = scan_scratch[512];
                                                let _e5834_ = scan_scratch[640];
                                                workgroupBarrier();
                                                if _e4562_ {
                                                    if (_e111_ == 0u) {
                                                        let _e6226_ = (_e5521_ < _e109_);
                                                        if _e6226_ {
                                                            if _e6226_ {
                                                            } else {
                                                                phi_20296_ = true;
                                                                break;
                                                            }
                                                            tile_adj_boundaries.member[_e5521_] = vec4<f32>(_e5829_, _e5830_, _e5831_, _e5832_);
                                                        }
                                                        let _e6229_ = (_e5521_ + 1u);
                                                        let _e6231_ = (_e6229_ < _e109_);
                                                        if _e6231_ {
                                                            if _e6231_ {
                                                            } else {
                                                                phi_20296_ = true;
                                                                break;
                                                            }
                                                            tile_adj_boundaries.member[_e6229_] = vec4<f32>(_e5833_, _e5834_, 0f, 0f);
                                                        }
                                                    }
                                                    phi_12618_ = _e4161_;
                                                    phi_12619_ = _e4165_;
                                                    phi_12620_ = _e4169_;
                                                    phi_12621_ = _e5296_;
                                                    phi_12622_ = _e5298_;
                                                    phi_12623_ = _e5300_;
                                                    phi_12624_ = _e5302_;
                                                    phi_12625_ = _e5304_;
                                                } else {
                                                    if _e294_ {
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12338_ = _e724_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12338_ = _e724_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12338_ = _e724_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12338_ = _e724_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5857_ = phi_12338_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                let _e5866_ = local_36_;
                                                                phi_12349_ = _e5866_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                let _e5863_ = local_35_;
                                                                phi_12349_ = _e5863_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                let _e5860_ = local_34_;
                                                                phi_12349_ = _e5860_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                let _e5869_ = local_37_;
                                                                phi_12349_ = _e5869_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5872_ = phi_12349_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                let _e5881_ = local_40_;
                                                                phi_12360_ = _e5881_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                let _e5878_ = local_39_;
                                                                phi_12360_ = _e5878_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                let _e5875_ = local_38_;
                                                                phi_12360_ = _e5875_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                let _e5884_ = local_41_;
                                                                phi_12360_ = _e5884_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5887_ = phi_12360_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12371_ = _e4135_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12371_ = _e4135_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12371_ = _e4135_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12371_ = _e4135_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5894_ = phi_12371_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12382_ = _e4133_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12382_ = _e4133_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12382_ = _e4133_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12382_ = _e4133_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5901_ = phi_12382_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12393_ = _e4155_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12393_ = _e4155_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12393_ = _e4155_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12393_ = _e4155_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5908_ = phi_12393_;
                                                        let _e5909_ = (_e5857_ - _e5887_);
                                                        let _e5916_ = ((_e5901_ - (_e5462_ * _e5908_)) + (2f * (((_e5828_.member * _e5533_[0]) + (_e5828_.member_1_ * _e5533_[1])) + _e5828_.member_4_)));
                                                        let _e5919_ = ((_e5894_ - _e5908_) + (2f * (((_e5828_.member_2_ * _e5533_[0]) + (_e5828_.member_3_ * _e5533_[1])) + _e5828_.member_5_)));
                                                        let _e5923_ = (_e5908_ + ((_e5477_ * _e5916_) + (_e5478_ * _e5919_)));
                                                        let _e5928_ = (_e5909_ * _e5919_);
                                                        let _e5930_ = (((_e5909_ * _e5916_) + (_e5872_ * _e5919_)) + (_e5430_ * _e5928_));
                                                        let _e5932_ = ((_e5872_ * _e5916_) + (_e5430_ * _e5930_));
                                                        let _e5934_ = -((_e5476_ * _e5476_));
                                                        let _e5948_ = select(0f, (((_e5477_ * _e5928_) + (_e5476_ * _e5930_)) + ((_e5934_ * ((2f * _e5430_) + _e5462_)) * _e5932_)), _e5406_);
                                                        let _e5949_ = (_e5948_ * _e5401_);
                                                        let _e5950_ = select(0f, ((-(((_e5476_ * _e5872_) + (_e5477_ * _e5909_))) * _e5908_) + ((_e5934_ * _e5430_) * _e5932_)), _e5438_);
                                                        if _e285_ {
                                                            if _e5377_ {
                                                                phi_12451_ = ((_e5948_ * _e5402_) * 0.6931472f);
                                                            } else {
                                                                phi_12451_ = 0f;
                                                            }
                                                            let _e5955_ = phi_12451_;
                                                            if _e5431_ {
                                                                phi_12456_ = (_e5950_ * _e4340_);
                                                            } else {
                                                                phi_12456_ = 0f;
                                                            }
                                                            let _e5958_ = phi_12456_;
                                                            phi_12465_ = type_22_(_e5923_, ((_e5955_ * _e4278_) + _e5958_), (_e5955_ * _e4309_), _e5949_, _e5950_, (_e5955_ * _e5346_), (_e5955_ * _e5370_), (_e5950_ * _e5432_));
                                                        } else {
                                                            phi_12465_ = type_22_(_e5923_, 0f, 0f, _e5949_, _e5950_, 0f, 0f, 0f);
                                                        }
                                                        let _e5967_ = phi_12465_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12485_ = vec4<f32>((_e4169_.x + _e5967_.member), _e4169_.y, _e4169_.z, _e4169_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12485_ = vec4<f32>(_e4169_.x, (_e4169_.y + _e5967_.member), _e4169_.z, _e4169_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12485_ = vec4<f32>(_e4169_.x, _e4169_.y, (_e4169_.z + _e5967_.member), _e4169_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12485_ = vec4<f32>(_e4169_.x, _e4169_.y, _e4169_.z, (_e4169_.w + _e5967_.member));
                                                                break;
                                                            }
                                                        }
                                                        let _e5999_ = phi_12485_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12497_ = vec4<f32>(_e5967_.member_1_, _e4165_.y, _e4165_.z, _e4165_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12497_ = vec4<f32>(_e4165_.x, _e5967_.member_1_, _e4165_.z, _e4165_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12497_ = vec4<f32>(_e4165_.x, _e4165_.y, _e5967_.member_1_, _e4165_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12497_ = vec4<f32>(_e4165_.x, _e4165_.y, _e4165_.z, _e5967_.member_1_);
                                                                break;
                                                            }
                                                        }
                                                        let _e6023_ = phi_12497_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12509_ = vec4<f32>(_e5967_.member_2_, _e4161_.y, _e4161_.z, _e4161_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12509_ = vec4<f32>(_e4161_.x, _e5967_.member_2_, _e4161_.z, _e4161_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12509_ = vec4<f32>(_e4161_.x, _e4161_.y, _e5967_.member_2_, _e4161_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12509_ = vec4<f32>(_e4161_.x, _e4161_.y, _e4161_.z, _e5967_.member_2_);
                                                                break;
                                                            }
                                                        }
                                                        let _e6047_ = phi_12509_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12529_ = vec4<f32>((_e5304_.x + _e5967_.member_3_), _e5304_.y, _e5304_.z, _e5304_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12529_ = vec4<f32>(_e5304_.x, (_e5304_.y + _e5967_.member_3_), _e5304_.z, _e5304_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12529_ = vec4<f32>(_e5304_.x, _e5304_.y, (_e5304_.z + _e5967_.member_3_), _e5304_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12529_ = vec4<f32>(_e5304_.x, _e5304_.y, _e5304_.z, (_e5304_.w + _e5967_.member_3_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6079_ = phi_12529_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12549_ = vec4<f32>((_e5302_.x + _e5967_.member_4_), _e5302_.y, _e5302_.z, _e5302_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12549_ = vec4<f32>(_e5302_.x, (_e5302_.y + _e5967_.member_4_), _e5302_.z, _e5302_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12549_ = vec4<f32>(_e5302_.x, _e5302_.y, (_e5302_.z + _e5967_.member_4_), _e5302_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12549_ = vec4<f32>(_e5302_.x, _e5302_.y, _e5302_.z, (_e5302_.w + _e5967_.member_4_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6111_ = phi_12549_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12569_ = vec4<f32>((_e5300_.x + _e5967_.member_5_), _e5300_.y, _e5300_.z, _e5300_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12569_ = vec4<f32>(_e5300_.x, (_e5300_.y + _e5967_.member_5_), _e5300_.z, _e5300_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12569_ = vec4<f32>(_e5300_.x, _e5300_.y, (_e5300_.z + _e5967_.member_5_), _e5300_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12569_ = vec4<f32>(_e5300_.x, _e5300_.y, _e5300_.z, (_e5300_.w + _e5967_.member_5_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6143_ = phi_12569_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12589_ = vec4<f32>((_e5298_.x + _e5967_.member_6_), _e5298_.y, _e5298_.z, _e5298_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12589_ = vec4<f32>(_e5298_.x, (_e5298_.y + _e5967_.member_6_), _e5298_.z, _e5298_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12589_ = vec4<f32>(_e5298_.x, _e5298_.y, (_e5298_.z + _e5967_.member_6_), _e5298_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12589_ = vec4<f32>(_e5298_.x, _e5298_.y, _e5298_.z, (_e5298_.w + _e5967_.member_6_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6175_ = phi_12589_;
                                                        switch bitcast<i32>(_e4185_) {
                                                            case 0: {
                                                                phi_12609_ = vec4<f32>((_e5296_.x + _e5967_.member_7_), _e5296_.y, _e5296_.z, _e5296_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12609_ = vec4<f32>(_e5296_.x, (_e5296_.y + _e5967_.member_7_), _e5296_.z, _e5296_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12609_ = vec4<f32>(_e5296_.x, _e5296_.y, (_e5296_.z + _e5967_.member_7_), _e5296_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12609_ = vec4<f32>(_e5296_.x, _e5296_.y, _e5296_.z, (_e5296_.w + _e5967_.member_7_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6207_ = phi_12609_;
                                                        phi_12610_ = _e6047_;
                                                        phi_12611_ = _e6023_;
                                                        phi_12612_ = _e5999_;
                                                        phi_12613_ = _e6207_;
                                                        phi_12614_ = _e6175_;
                                                        phi_12615_ = _e6143_;
                                                        phi_12616_ = _e6111_;
                                                        phi_12617_ = _e6079_;
                                                    } else {
                                                        phi_12610_ = _e4161_;
                                                        phi_12611_ = _e4165_;
                                                        phi_12612_ = _e4169_;
                                                        phi_12613_ = _e5296_;
                                                        phi_12614_ = _e5298_;
                                                        phi_12615_ = _e5300_;
                                                        phi_12616_ = _e5302_;
                                                        phi_12617_ = _e5304_;
                                                    }
                                                    let _e6209_ = phi_12610_;
                                                    let _e6211_ = phi_12611_;
                                                    let _e6213_ = phi_12612_;
                                                    let _e6215_ = phi_12613_;
                                                    let _e6217_ = phi_12614_;
                                                    let _e6219_ = phi_12615_;
                                                    let _e6221_ = phi_12616_;
                                                    let _e6223_ = phi_12617_;
                                                    phi_12618_ = _e6209_;
                                                    phi_12619_ = _e6211_;
                                                    phi_12620_ = _e6213_;
                                                    phi_12621_ = _e6215_;
                                                    phi_12622_ = _e6217_;
                                                    phi_12623_ = _e6219_;
                                                    phi_12624_ = _e6221_;
                                                    phi_12625_ = _e6223_;
                                                }
                                                let _e6235_ = phi_12618_;
                                                let _e6237_ = phi_12619_;
                                                let _e6239_ = phi_12620_;
                                                let _e6241_ = phi_12621_;
                                                let _e6243_ = phi_12622_;
                                                let _e6245_ = phi_12623_;
                                                let _e6247_ = phi_12624_;
                                                let _e6249_ = phi_12625_;
                                                phi_20298_ = _e5766_;
                                                phi_12626_ = _e6235_;
                                                phi_12627_ = _e6237_;
                                                phi_12628_ = _e6239_;
                                                phi_12629_ = _e6241_;
                                                phi_12630_ = _e6243_;
                                                phi_12631_ = _e6245_;
                                                phi_12632_ = _e6247_;
                                                phi_12633_ = _e6249_;
                                            }
                                            let _e6251_ = phi_20298_;
                                            let _e6253_ = phi_12626_;
                                            let _e6255_ = phi_12627_;
                                            let _e6257_ = phi_12628_;
                                            let _e6259_ = phi_12629_;
                                            let _e6261_ = phi_12630_;
                                            let _e6263_ = phi_12631_;
                                            let _e6265_ = phi_12632_;
                                            let _e6267_ = phi_12633_;
                                            phi_20297_ = _e6251_;
                                            phi_8675_ = _e6253_;
                                            phi_8678_ = _e5290_;
                                            phi_8680_ = _e6255_;
                                            phi_8682_ = _e5292_;
                                            phi_8684_ = _e6257_;
                                            phi_8686_ = _e5294_;
                                            phi_8688_ = _e6259_;
                                            phi_8690_ = _e6261_;
                                            phi_8692_ = _e6263_;
                                            phi_8694_ = _e6265_;
                                            phi_8696_ = _e6267_;
                                            phi_8698_ = (_e4183_ + 1u);
                                        } else {
                                            phi_20297_ = _e4159_;
                                            phi_8675_ = vec4<f32>();
                                            phi_8678_ = vec4<f32>();
                                            phi_8680_ = vec4<f32>();
                                            phi_8682_ = vec4<f32>();
                                            phi_8684_ = vec4<f32>();
                                            phi_8686_ = vec4<f32>();
                                            phi_8688_ = vec4<f32>();
                                            phi_8690_ = vec4<f32>();
                                            phi_8692_ = vec4<f32>();
                                            phi_8694_ = vec4<f32>();
                                            phi_8696_ = vec4<f32>();
                                            phi_8698_ = u32();
                                        }
                                        let _e6270_ = phi_20297_;
                                        let _e6272_ = phi_8675_;
                                        let _e6274_ = phi_8678_;
                                        let _e6276_ = phi_8680_;
                                        let _e6278_ = phi_8682_;
                                        let _e6280_ = phi_8684_;
                                        let _e6282_ = phi_8686_;
                                        let _e6284_ = phi_8688_;
                                        let _e6286_ = phi_8690_;
                                        let _e6288_ = phi_8692_;
                                        let _e6290_ = phi_8694_;
                                        let _e6292_ = phi_8696_;
                                        let _e6294_ = phi_8698_;
                                        phi_19952_ = _e6270_;
                                        phi_8674_ = _e6272_;
                                        phi_8677_ = _e6274_;
                                        phi_8679_ = _e6276_;
                                        phi_8681_ = _e6278_;
                                        phi_8683_ = _e6280_;
                                        phi_8685_ = _e6282_;
                                        phi_8687_ = _e6284_;
                                        phi_8689_ = _e6286_;
                                        phi_8691_ = _e6288_;
                                        phi_8693_ = _e6290_;
                                        phi_8695_ = _e6292_;
                                        phi_8697_ = _e6294_;
                                        phi_20296_ = _e6270_;
                                        if !(_e4184_) {
                                            break;
                                        }
                                    }
                                    let _e6297_ = phi_20296_;
                                    if _e6297_ {
                                        break;
                                    }
                                    if (_e140_ == 2u) {
                                        if _e294_ {
                                            let _e6299_ = (_e302_ * _e289_);
                                            if (_e288_ == 0u) {
                                                if _e137_ {
                                                    let _e6656_ = bitcast<u32>(_e730_.x);
                                                    let _e6657_ = (_e6656_ & 2139095040u);
                                                    if (_e6657_ == 2139095040u) {
                                                        phi_12661_ = true;
                                                    } else {
                                                        phi_12661_ = (_e6657_ == 0u);
                                                    }
                                                    let _e6661_ = phi_12661_;
                                                    let _e6665_ = bitcast<u32>(_e730_.y);
                                                    let _e6666_ = (_e6665_ & 2139095040u);
                                                    if (_e6666_ == 2139095040u) {
                                                        phi_12678_ = true;
                                                    } else {
                                                        phi_12678_ = (_e6666_ == 0u);
                                                    }
                                                    let _e6670_ = phi_12678_;
                                                    let _e6674_ = bitcast<u32>(_e730_.z);
                                                    let _e6675_ = (_e6674_ & 2139095040u);
                                                    if (_e6675_ == 2139095040u) {
                                                        phi_12695_ = true;
                                                    } else {
                                                        phi_12695_ = (_e6675_ == 0u);
                                                    }
                                                    let _e6679_ = phi_12695_;
                                                    let _e6683_ = local_58_;
                                                    let _e6688_ = local_59_;
                                                    let _e6694_ = local_60_;
                                                    let _e6700_ = local_61_;
                                                    let _e6705_ = bitcast<u32>(((((_e6683_.x * _e246_.x) + (_e6688_.y * _e246_.y)) + (_e6694_.z * _e246_.z)) + (_e6700_.w * _e246_.w)));
                                                    let _e6706_ = (_e6705_ & 2139095040u);
                                                    if (_e6706_ == 2139095040u) {
                                                        phi_12726_ = true;
                                                    } else {
                                                        phi_12726_ = (_e6706_ == 0u);
                                                    }
                                                    let _e6710_ = phi_12726_;
                                                    let _e6724_ = bitcast<u32>(((((_e6683_.x * _e260_.x) + (_e6688_.y * _e260_.y)) + (_e6694_.z * _e260_.z)) + (_e6700_.w * _e260_.w)));
                                                    let _e6725_ = (_e6724_ & 2139095040u);
                                                    if (_e6725_ == 2139095040u) {
                                                        phi_12757_ = true;
                                                    } else {
                                                        phi_12757_ = (_e6725_ == 0u);
                                                    }
                                                    let _e6729_ = phi_12757_;
                                                    let _e6743_ = bitcast<u32>(((((_e6683_.x * _e274_.x) + (_e6688_.y * _e274_.y)) + (_e6694_.z * _e274_.z)) + (_e6700_.w * _e274_.w)));
                                                    let _e6744_ = (_e6743_ & 2139095040u);
                                                    if (_e6744_ == 2139095040u) {
                                                        phi_12788_ = true;
                                                    } else {
                                                        phi_12788_ = (_e6744_ == 0u);
                                                    }
                                                    let _e6748_ = phi_12788_;
                                                    let _e6753_ = local_62_;
                                                    let _e6756_ = local_63_;
                                                    let _e6759_ = local_64_;
                                                    phi_13144_ = type_32_(vec4<f32>(bitcast<f32>(select(_e6705_, 0u, _e6710_)), bitcast<f32>(select(_e6724_, 0u, _e6729_)), bitcast<f32>(select(_e6743_, 0u, _e6748_)), 0f), vec4<f32>(0f, 0f, 0f, 0f), (_e6753_ * bitcast<f32>(select(_e6656_, 0u, _e6661_))), vec4<f32>(0f, 0f, 0f, 0f), (_e6756_ * bitcast<f32>(select(_e6665_, 0u, _e6670_))), vec4<f32>(0f, 0f, 0f, 0f), (_e6759_ * bitcast<f32>(select(_e6674_, 0u, _e6679_))), vec4<f32>(0f, 0f, 0f, 0f));
                                                } else {
                                                    let _e6399_ = bitcast<u32>(_e730_.x);
                                                    let _e6400_ = (_e6399_ & 2139095040u);
                                                    if (_e6400_ == 2139095040u) {
                                                        phi_12810_ = true;
                                                    } else {
                                                        phi_12810_ = (_e6400_ == 0u);
                                                    }
                                                    let _e6404_ = phi_12810_;
                                                    let _e6406_ = bitcast<f32>(select(_e6399_, 0u, _e6404_));
                                                    let _e6408_ = bitcast<u32>(_e730_.y);
                                                    let _e6409_ = (_e6408_ & 2139095040u);
                                                    if (_e6409_ == 2139095040u) {
                                                        phi_12827_ = true;
                                                    } else {
                                                        phi_12827_ = (_e6409_ == 0u);
                                                    }
                                                    let _e6413_ = phi_12827_;
                                                    let _e6415_ = bitcast<f32>(select(_e6408_, 0u, _e6413_));
                                                    let _e6417_ = bitcast<u32>(_e730_.z);
                                                    let _e6418_ = (_e6417_ & 2139095040u);
                                                    if (_e6418_ == 2139095040u) {
                                                        phi_12844_ = true;
                                                    } else {
                                                        phi_12844_ = (_e6418_ == 0u);
                                                    }
                                                    let _e6422_ = phi_12844_;
                                                    let _e6424_ = bitcast<f32>(select(_e6417_, 0u, _e6422_));
                                                    let _e6426_ = bitcast<u32>(_e730_.w);
                                                    let _e6427_ = (_e6426_ & 2139095040u);
                                                    if (_e6427_ == 2139095040u) {
                                                        phi_12861_ = true;
                                                    } else {
                                                        phi_12861_ = (_e6427_ == 0u);
                                                    }
                                                    let _e6431_ = phi_12861_;
                                                    let _e6433_ = bitcast<f32>(select(_e6426_, 0u, _e6431_));
                                                    let _e6435_ = bitcast<u32>(_e728_.x);
                                                    let _e6436_ = (_e6435_ & 2139095040u);
                                                    if (_e6436_ == 2139095040u) {
                                                        phi_12878_ = true;
                                                    } else {
                                                        phi_12878_ = (_e6436_ == 0u);
                                                    }
                                                    let _e6440_ = phi_12878_;
                                                    let _e6442_ = bitcast<f32>(select(_e6435_, 0u, _e6440_));
                                                    let _e6444_ = bitcast<u32>(_e728_.y);
                                                    let _e6445_ = (_e6444_ & 2139095040u);
                                                    if (_e6445_ == 2139095040u) {
                                                        phi_12895_ = true;
                                                    } else {
                                                        phi_12895_ = (_e6445_ == 0u);
                                                    }
                                                    let _e6449_ = phi_12895_;
                                                    let _e6451_ = bitcast<f32>(select(_e6444_, 0u, _e6449_));
                                                    let _e6453_ = (0.5f * (_e6406_ + _e6415_));
                                                    let _e6455_ = (0.5f * (_e6406_ - _e6415_));
                                                    let _e6457_ = (0.5f * (_e6424_ + _e6433_));
                                                    let _e6459_ = (0.5f * (_e6424_ - _e6433_));
                                                    let _e6461_ = (0.5f * (_e6442_ + _e6451_));
                                                    let _e6463_ = (0.5f * (_e6442_ - _e6451_));
                                                    let _e6465_ = local_50_;
                                                    let _e6468_ = local_51_;
                                                    let _e6470_ = (_e6465_.x + _e6468_.x);
                                                    let _e6472_ = local_52_;
                                                    let _e6475_ = local_53_;
                                                    let _e6477_ = (_e6472_.y + _e6475_.y);
                                                    let _e6479_ = local_54_;
                                                    let _e6482_ = local_55_;
                                                    let _e6484_ = (_e6479_.z + _e6482_.z);
                                                    let _e6486_ = local_56_;
                                                    let _e6489_ = local_57_;
                                                    let _e6491_ = (_e6486_.w + _e6489_.w);
                                                    let _e6492_ = (_e6465_.x - _e6468_.x);
                                                    let _e6493_ = (_e6472_.y - _e6475_.y);
                                                    let _e6494_ = (_e6479_.z - _e6482_.z);
                                                    let _e6495_ = (_e6486_.w - _e6489_.w);
                                                    let _e6506_ = ((((_e6470_ * _e246_.x) + (_e6477_ * _e246_.y)) + (_e6484_ * _e246_.z)) + (_e6491_ * _e246_.w));
                                                    let _e6517_ = ((((_e6492_ * _e253_.x) + (_e6493_ * _e253_.y)) + (_e6494_ * _e253_.z)) + (_e6495_ * _e253_.w));
                                                    let _e6528_ = ((((_e6470_ * _e260_.x) + (_e6477_ * _e260_.y)) + (_e6484_ * _e260_.z)) + (_e6491_ * _e260_.w));
                                                    let _e6539_ = ((((_e6492_ * _e267_.x) + (_e6493_ * _e267_.y)) + (_e6494_ * _e267_.z)) + (_e6495_ * _e267_.w));
                                                    let _e6550_ = ((((_e6470_ * _e274_.x) + (_e6477_ * _e274_.y)) + (_e6484_ * _e274_.z)) + (_e6491_ * _e274_.w));
                                                    let _e6561_ = ((((_e6492_ * _e281_.x) + (_e6493_ * _e281_.y)) + (_e6494_ * _e281_.z)) + (_e6495_ * _e281_.w));
                                                    let _e6564_ = bitcast<u32>((0.5f * (_e6506_ + _e6517_)));
                                                    let _e6565_ = (_e6564_ & 2139095040u);
                                                    if (_e6565_ == 2139095040u) {
                                                        phi_13015_ = true;
                                                    } else {
                                                        phi_13015_ = (_e6565_ == 0u);
                                                    }
                                                    let _e6569_ = phi_13015_;
                                                    let _e6574_ = bitcast<u32>((0.5f * (_e6506_ - _e6517_)));
                                                    let _e6575_ = (_e6574_ & 2139095040u);
                                                    if (_e6575_ == 2139095040u) {
                                                        phi_13033_ = true;
                                                    } else {
                                                        phi_13033_ = (_e6575_ == 0u);
                                                    }
                                                    let _e6579_ = phi_13033_;
                                                    let _e6584_ = bitcast<u32>((0.5f * (_e6528_ + _e6539_)));
                                                    let _e6585_ = (_e6584_ & 2139095040u);
                                                    if (_e6585_ == 2139095040u) {
                                                        phi_13051_ = true;
                                                    } else {
                                                        phi_13051_ = (_e6585_ == 0u);
                                                    }
                                                    let _e6589_ = phi_13051_;
                                                    let _e6594_ = bitcast<u32>((0.5f * (_e6528_ - _e6539_)));
                                                    let _e6595_ = (_e6594_ & 2139095040u);
                                                    if (_e6595_ == 2139095040u) {
                                                        phi_13069_ = true;
                                                    } else {
                                                        phi_13069_ = (_e6595_ == 0u);
                                                    }
                                                    let _e6599_ = phi_13069_;
                                                    let _e6605_ = bitcast<u32>((0.5f * (_e6550_ + _e6561_)));
                                                    let _e6606_ = (_e6605_ & 2139095040u);
                                                    if (_e6606_ == 2139095040u) {
                                                        phi_13088_ = true;
                                                    } else {
                                                        phi_13088_ = (_e6606_ == 0u);
                                                    }
                                                    let _e6610_ = phi_13088_;
                                                    let _e6615_ = bitcast<u32>((0.5f * (_e6550_ - _e6561_)));
                                                    let _e6616_ = (_e6615_ & 2139095040u);
                                                    if (_e6616_ == 2139095040u) {
                                                        phi_13106_ = true;
                                                    } else {
                                                        phi_13106_ = (_e6616_ == 0u);
                                                    }
                                                    let _e6620_ = phi_13106_;
                                                    phi_13144_ = type_32_(vec4<f32>(bitcast<f32>(select(_e6564_, 0u, _e6569_)), bitcast<f32>(select(_e6574_, 0u, _e6579_)), bitcast<f32>(select(_e6584_, 0u, _e6589_)), bitcast<f32>(select(_e6594_, 0u, _e6599_))), vec4<f32>(bitcast<f32>(select(_e6605_, 0u, _e6610_)), bitcast<f32>(select(_e6615_, 0u, _e6620_)), 0f, 0f), vec4<f32>((_e6470_ * _e6453_), (_e6477_ * _e6453_), (_e6484_ * _e6453_), (_e6491_ * _e6453_)), vec4<f32>((_e6492_ * _e6455_), (_e6493_ * _e6455_), (_e6494_ * _e6455_), (_e6495_ * _e6455_)), vec4<f32>((_e6470_ * _e6457_), (_e6477_ * _e6457_), (_e6484_ * _e6457_), (_e6491_ * _e6457_)), vec4<f32>((_e6492_ * _e6459_), (_e6493_ * _e6459_), (_e6494_ * _e6459_), (_e6495_ * _e6459_)), vec4<f32>((_e6470_ * _e6461_), (_e6477_ * _e6461_), (_e6484_ * _e6461_), (_e6491_ * _e6461_)), vec4<f32>((_e6492_ * _e6463_), (_e6493_ * _e6463_), (_e6494_ * _e6463_), (_e6495_ * _e6463_)));
                                                }
                                                let _e6763_ = phi_13144_;
                                                let _e6771_ = (_e6299_ < _e105_);
                                                if _e6771_ {
                                                    if _e6771_ {
                                                    } else {
                                                        break;
                                                    }
                                                    downstream_adjs.member[_e6299_] = _e6763_.member;
                                                }
                                                if _e137_ {
                                                } else {
                                                    let _e6774_ = (_e6299_ + 1u);
                                                    let _e6776_ = (_e6774_ < _e105_);
                                                    if _e6776_ {
                                                        if _e6776_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6774_] = _e6763_.member_1_;
                                                    }
                                                }
                                                phi_13339_ = _e6763_.member_7_;
                                                phi_13340_ = _e6763_.member_6_;
                                                phi_13341_ = _e6763_.member_5_;
                                                phi_13342_ = _e6763_.member_4_;
                                                phi_13343_ = _e6763_.member_3_;
                                                phi_13344_ = _e6763_.member_2_;
                                            } else {
                                                let _e6302_ = local_42_;
                                                let _e6304_ = bitcast<u32>(_e6302_.x);
                                                let _e6305_ = (_e6304_ & 2139095040u);
                                                if (_e6305_ == 2139095040u) {
                                                    phi_13188_ = true;
                                                } else {
                                                    phi_13188_ = (_e6305_ == 0u);
                                                }
                                                let _e6309_ = phi_13188_;
                                                let _e6313_ = local_43_;
                                                let _e6315_ = bitcast<u32>(_e6313_.y);
                                                let _e6316_ = (_e6315_ & 2139095040u);
                                                if (_e6316_ == 2139095040u) {
                                                    phi_13205_ = true;
                                                } else {
                                                    phi_13205_ = (_e6316_ == 0u);
                                                }
                                                let _e6320_ = phi_13205_;
                                                let _e6324_ = local_44_;
                                                let _e6326_ = bitcast<u32>(_e6324_.z);
                                                let _e6327_ = (_e6326_ & 2139095040u);
                                                if (_e6327_ == 2139095040u) {
                                                    phi_13222_ = true;
                                                } else {
                                                    phi_13222_ = (_e6327_ == 0u);
                                                }
                                                let _e6331_ = phi_13222_;
                                                let _e6335_ = local_45_;
                                                let _e6337_ = bitcast<u32>(_e6335_.w);
                                                let _e6338_ = (_e6337_ & 2139095040u);
                                                if (_e6338_ == 2139095040u) {
                                                    phi_13239_ = true;
                                                } else {
                                                    phi_13239_ = (_e6338_ == 0u);
                                                }
                                                let _e6342_ = phi_13239_;
                                                let _e6346_ = (_e6299_ < _e105_);
                                                if _e6346_ {
                                                    if _e6346_ {
                                                    } else {
                                                        break;
                                                    }
                                                    downstream_adjs.member[_e6299_] = vec4<f32>(bitcast<f32>(select(_e6304_, 0u, _e6309_)), bitcast<f32>(select(_e6315_, 0u, _e6320_)), bitcast<f32>(select(_e6326_, 0u, _e6331_)), bitcast<f32>(select(_e6337_, 0u, _e6342_)));
                                                }
                                                if _e137_ {
                                                } else {
                                                    let _e6349_ = (_e6299_ + 1u);
                                                    let _e6351_ = local_46_;
                                                    let _e6353_ = bitcast<u32>(_e6351_.x);
                                                    let _e6354_ = (_e6353_ & 2139095040u);
                                                    if (_e6354_ == 2139095040u) {
                                                        phi_13271_ = true;
                                                    } else {
                                                        phi_13271_ = (_e6354_ == 0u);
                                                    }
                                                    let _e6358_ = phi_13271_;
                                                    let _e6362_ = local_47_;
                                                    let _e6364_ = bitcast<u32>(_e6362_.y);
                                                    let _e6365_ = (_e6364_ & 2139095040u);
                                                    if (_e6365_ == 2139095040u) {
                                                        phi_13288_ = true;
                                                    } else {
                                                        phi_13288_ = (_e6365_ == 0u);
                                                    }
                                                    let _e6369_ = phi_13288_;
                                                    let _e6373_ = local_48_;
                                                    let _e6375_ = bitcast<u32>(_e6373_.z);
                                                    let _e6376_ = (_e6375_ & 2139095040u);
                                                    if (_e6376_ == 2139095040u) {
                                                        phi_13305_ = true;
                                                    } else {
                                                        phi_13305_ = (_e6376_ == 0u);
                                                    }
                                                    let _e6380_ = phi_13305_;
                                                    let _e6384_ = local_49_;
                                                    let _e6386_ = bitcast<u32>(_e6384_.w);
                                                    let _e6387_ = (_e6386_ & 2139095040u);
                                                    if (_e6387_ == 2139095040u) {
                                                        phi_13322_ = true;
                                                    } else {
                                                        phi_13322_ = (_e6387_ == 0u);
                                                    }
                                                    let _e6391_ = phi_13322_;
                                                    let _e6395_ = (_e6349_ < _e105_);
                                                    if _e6395_ {
                                                        if _e6395_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6349_] = vec4<f32>(bitcast<f32>(select(_e6353_, 0u, _e6358_)), bitcast<f32>(select(_e6364_, 0u, _e6369_)), bitcast<f32>(select(_e6375_, 0u, _e6380_)), bitcast<f32>(select(_e6386_, 0u, _e6391_)));
                                                    }
                                                }
                                                phi_13339_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_13340_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_13341_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_13342_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_13343_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_13344_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e6780_ = phi_13339_;
                                            let _e6782_ = phi_13340_;
                                            let _e6784_ = phi_13341_;
                                            let _e6786_ = phi_13342_;
                                            let _e6788_ = phi_13343_;
                                            let _e6790_ = phi_13344_;
                                            if _e285_ {
                                                let _e6793_ = ((_e303_ * _e289_) + (_e302_ * _e290_));
                                                if _e137_ {
                                                    let _e6990_ = local_81_;
                                                    let _e6992_ = bitcast<u32>(_e6990_.x);
                                                    let _e6993_ = (_e6992_ & 2139095040u);
                                                    if (_e6993_ == 2139095040u) {
                                                        phi_13365_ = true;
                                                    } else {
                                                        phi_13365_ = (_e6993_ == 0u);
                                                    }
                                                    let _e6997_ = phi_13365_;
                                                    let _e7001_ = local_82_;
                                                    let _e7003_ = bitcast<u32>(_e7001_.y);
                                                    let _e7004_ = (_e7003_ & 2139095040u);
                                                    if (_e7004_ == 2139095040u) {
                                                        phi_13382_ = true;
                                                    } else {
                                                        phi_13382_ = (_e7004_ == 0u);
                                                    }
                                                    let _e7008_ = phi_13382_;
                                                    let _e7012_ = local_83_;
                                                    let _e7014_ = bitcast<u32>(_e7012_.z);
                                                    let _e7015_ = (_e7014_ & 2139095040u);
                                                    if (_e7015_ == 2139095040u) {
                                                        phi_13399_ = true;
                                                    } else {
                                                        phi_13399_ = (_e7015_ == 0u);
                                                    }
                                                    let _e7019_ = phi_13399_;
                                                    let _e7023_ = local_84_;
                                                    let _e7025_ = bitcast<u32>(_e7023_.w);
                                                    let _e7026_ = (_e7025_ & 2139095040u);
                                                    if (_e7026_ == 2139095040u) {
                                                        phi_13416_ = true;
                                                    } else {
                                                        phi_13416_ = (_e7026_ == 0u);
                                                    }
                                                    let _e7030_ = phi_13416_;
                                                    let _e7034_ = (_e6793_ < _e105_);
                                                    if _e7034_ {
                                                        if _e7034_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6793_] = vec4<f32>(bitcast<f32>(select(_e6992_, 0u, _e6997_)), bitcast<f32>(select(_e7003_, 0u, _e7008_)), bitcast<f32>(select(_e7014_, 0u, _e7019_)), bitcast<f32>(select(_e7025_, 0u, _e7030_)));
                                                    }
                                                    let _e7037_ = (_e6793_ + 1u);
                                                    let _e7039_ = local_85_;
                                                    let _e7041_ = bitcast<u32>(_e7039_.x);
                                                    let _e7042_ = (_e7041_ & 2139095040u);
                                                    if (_e7042_ == 2139095040u) {
                                                        phi_13445_ = true;
                                                    } else {
                                                        phi_13445_ = (_e7042_ == 0u);
                                                    }
                                                    let _e7046_ = phi_13445_;
                                                    let _e7050_ = local_86_;
                                                    let _e7052_ = bitcast<u32>(_e7050_.y);
                                                    let _e7053_ = (_e7052_ & 2139095040u);
                                                    if (_e7053_ == 2139095040u) {
                                                        phi_13462_ = true;
                                                    } else {
                                                        phi_13462_ = (_e7053_ == 0u);
                                                    }
                                                    let _e7057_ = phi_13462_;
                                                    let _e7061_ = local_87_;
                                                    let _e7063_ = bitcast<u32>(_e7061_.z);
                                                    let _e7064_ = (_e7063_ & 2139095040u);
                                                    if (_e7064_ == 2139095040u) {
                                                        phi_13479_ = true;
                                                    } else {
                                                        phi_13479_ = (_e7064_ == 0u);
                                                    }
                                                    let _e7068_ = phi_13479_;
                                                    let _e7072_ = local_88_;
                                                    let _e7074_ = bitcast<u32>(_e7072_.w);
                                                    let _e7075_ = (_e7074_ & 2139095040u);
                                                    if (_e7075_ == 2139095040u) {
                                                        phi_13496_ = true;
                                                    } else {
                                                        phi_13496_ = (_e7075_ == 0u);
                                                    }
                                                    let _e7079_ = phi_13496_;
                                                    let _e7083_ = (_e7037_ < _e105_);
                                                    if _e7083_ {
                                                        if _e7083_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e7037_] = vec4<f32>(bitcast<f32>(select(_e7041_, 0u, _e7046_)), bitcast<f32>(select(_e7052_, 0u, _e7057_)), bitcast<f32>(select(_e7063_, 0u, _e7068_)), bitcast<f32>(select(_e7074_, 0u, _e7079_)));
                                                    }
                                                } else {
                                                    let _e6795_ = local_65_;
                                                    let _e6797_ = bitcast<u32>(_e6795_.x);
                                                    let _e6798_ = (_e6797_ & 2139095040u);
                                                    if (_e6798_ == 2139095040u) {
                                                        phi_13524_ = true;
                                                    } else {
                                                        phi_13524_ = (_e6798_ == 0u);
                                                    }
                                                    let _e6802_ = phi_13524_;
                                                    let _e6806_ = local_66_;
                                                    let _e6808_ = bitcast<u32>(_e6806_.y);
                                                    let _e6809_ = (_e6808_ & 2139095040u);
                                                    if (_e6809_ == 2139095040u) {
                                                        phi_13541_ = true;
                                                    } else {
                                                        phi_13541_ = (_e6809_ == 0u);
                                                    }
                                                    let _e6813_ = phi_13541_;
                                                    let _e6817_ = local_67_;
                                                    let _e6819_ = bitcast<u32>(_e6817_.z);
                                                    let _e6820_ = (_e6819_ & 2139095040u);
                                                    if (_e6820_ == 2139095040u) {
                                                        phi_13558_ = true;
                                                    } else {
                                                        phi_13558_ = (_e6820_ == 0u);
                                                    }
                                                    let _e6824_ = phi_13558_;
                                                    let _e6828_ = local_68_;
                                                    let _e6830_ = bitcast<u32>(_e6828_.w);
                                                    let _e6831_ = (_e6830_ & 2139095040u);
                                                    if (_e6831_ == 2139095040u) {
                                                        phi_13575_ = true;
                                                    } else {
                                                        phi_13575_ = (_e6831_ == 0u);
                                                    }
                                                    let _e6835_ = phi_13575_;
                                                    let _e6839_ = (_e6793_ < _e105_);
                                                    if _e6839_ {
                                                        if _e6839_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6793_] = vec4<f32>(bitcast<f32>(select(_e6797_, 0u, _e6802_)), bitcast<f32>(select(_e6808_, 0u, _e6813_)), bitcast<f32>(select(_e6819_, 0u, _e6824_)), bitcast<f32>(select(_e6830_, 0u, _e6835_)));
                                                    }
                                                    let _e6842_ = (_e6793_ + 1u);
                                                    let _e6844_ = local_69_;
                                                    let _e6846_ = bitcast<u32>(_e6844_.x);
                                                    let _e6847_ = (_e6846_ & 2139095040u);
                                                    if (_e6847_ == 2139095040u) {
                                                        phi_13604_ = true;
                                                    } else {
                                                        phi_13604_ = (_e6847_ == 0u);
                                                    }
                                                    let _e6851_ = phi_13604_;
                                                    let _e6855_ = local_70_;
                                                    let _e6857_ = bitcast<u32>(_e6855_.y);
                                                    let _e6858_ = (_e6857_ & 2139095040u);
                                                    if (_e6858_ == 2139095040u) {
                                                        phi_13621_ = true;
                                                    } else {
                                                        phi_13621_ = (_e6858_ == 0u);
                                                    }
                                                    let _e6862_ = phi_13621_;
                                                    let _e6866_ = local_71_;
                                                    let _e6868_ = bitcast<u32>(_e6866_.z);
                                                    let _e6869_ = (_e6868_ & 2139095040u);
                                                    if (_e6869_ == 2139095040u) {
                                                        phi_13638_ = true;
                                                    } else {
                                                        phi_13638_ = (_e6869_ == 0u);
                                                    }
                                                    let _e6873_ = phi_13638_;
                                                    let _e6877_ = local_72_;
                                                    let _e6879_ = bitcast<u32>(_e6877_.w);
                                                    let _e6880_ = (_e6879_ & 2139095040u);
                                                    if (_e6880_ == 2139095040u) {
                                                        phi_13655_ = true;
                                                    } else {
                                                        phi_13655_ = (_e6880_ == 0u);
                                                    }
                                                    let _e6884_ = phi_13655_;
                                                    let _e6888_ = (_e6842_ < _e105_);
                                                    if _e6888_ {
                                                        if _e6888_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6842_] = vec4<f32>(bitcast<f32>(select(_e6846_, 0u, _e6851_)), bitcast<f32>(select(_e6857_, 0u, _e6862_)), bitcast<f32>(select(_e6868_, 0u, _e6873_)), bitcast<f32>(select(_e6879_, 0u, _e6884_)));
                                                    }
                                                    let _e6891_ = (_e6793_ + 2u);
                                                    let _e6893_ = local_73_;
                                                    let _e6895_ = bitcast<u32>(_e6893_.x);
                                                    let _e6896_ = (_e6895_ & 2139095040u);
                                                    if (_e6896_ == 2139095040u) {
                                                        phi_13684_ = true;
                                                    } else {
                                                        phi_13684_ = (_e6896_ == 0u);
                                                    }
                                                    let _e6900_ = phi_13684_;
                                                    let _e6904_ = local_74_;
                                                    let _e6906_ = bitcast<u32>(_e6904_.y);
                                                    let _e6907_ = (_e6906_ & 2139095040u);
                                                    if (_e6907_ == 2139095040u) {
                                                        phi_13701_ = true;
                                                    } else {
                                                        phi_13701_ = (_e6907_ == 0u);
                                                    }
                                                    let _e6911_ = phi_13701_;
                                                    let _e6915_ = local_75_;
                                                    let _e6917_ = bitcast<u32>(_e6915_.z);
                                                    let _e6918_ = (_e6917_ & 2139095040u);
                                                    if (_e6918_ == 2139095040u) {
                                                        phi_13718_ = true;
                                                    } else {
                                                        phi_13718_ = (_e6918_ == 0u);
                                                    }
                                                    let _e6922_ = phi_13718_;
                                                    let _e6926_ = local_76_;
                                                    let _e6928_ = bitcast<u32>(_e6926_.w);
                                                    let _e6929_ = (_e6928_ & 2139095040u);
                                                    if (_e6929_ == 2139095040u) {
                                                        phi_13735_ = true;
                                                    } else {
                                                        phi_13735_ = (_e6929_ == 0u);
                                                    }
                                                    let _e6933_ = phi_13735_;
                                                    let _e6937_ = (_e6891_ < _e105_);
                                                    if _e6937_ {
                                                        if _e6937_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6891_] = vec4<f32>(bitcast<f32>(select(_e6895_, 0u, _e6900_)), bitcast<f32>(select(_e6906_, 0u, _e6911_)), bitcast<f32>(select(_e6917_, 0u, _e6922_)), bitcast<f32>(select(_e6928_, 0u, _e6933_)));
                                                    }
                                                    let _e6940_ = (_e6793_ + 3u);
                                                    let _e6942_ = local_77_;
                                                    let _e6944_ = bitcast<u32>(_e6942_.x);
                                                    let _e6945_ = (_e6944_ & 2139095040u);
                                                    if (_e6945_ == 2139095040u) {
                                                        phi_13764_ = true;
                                                    } else {
                                                        phi_13764_ = (_e6945_ == 0u);
                                                    }
                                                    let _e6949_ = phi_13764_;
                                                    let _e6953_ = local_78_;
                                                    let _e6955_ = bitcast<u32>(_e6953_.y);
                                                    let _e6956_ = (_e6955_ & 2139095040u);
                                                    if (_e6956_ == 2139095040u) {
                                                        phi_13781_ = true;
                                                    } else {
                                                        phi_13781_ = (_e6956_ == 0u);
                                                    }
                                                    let _e6960_ = phi_13781_;
                                                    let _e6964_ = local_79_;
                                                    let _e6966_ = bitcast<u32>(_e6964_.z);
                                                    let _e6967_ = (_e6966_ & 2139095040u);
                                                    if (_e6967_ == 2139095040u) {
                                                        phi_13798_ = true;
                                                    } else {
                                                        phi_13798_ = (_e6967_ == 0u);
                                                    }
                                                    let _e6971_ = phi_13798_;
                                                    let _e6975_ = local_80_;
                                                    let _e6977_ = bitcast<u32>(_e6975_.w);
                                                    let _e6978_ = (_e6977_ & 2139095040u);
                                                    if (_e6978_ == 2139095040u) {
                                                        phi_13815_ = true;
                                                    } else {
                                                        phi_13815_ = (_e6978_ == 0u);
                                                    }
                                                    let _e6982_ = phi_13815_;
                                                    let _e6986_ = (_e6940_ < _e105_);
                                                    if _e6986_ {
                                                        if _e6986_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6940_] = vec4<f32>(bitcast<f32>(select(_e6944_, 0u, _e6949_)), bitcast<f32>(select(_e6955_, 0u, _e6960_)), bitcast<f32>(select(_e6966_, 0u, _e6971_)), bitcast<f32>(select(_e6977_, 0u, _e6982_)));
                                                    }
                                                }
                                            }
                                            phi_13832_ = _e6780_;
                                            phi_13833_ = _e6782_;
                                            phi_13834_ = _e6784_;
                                            phi_13835_ = _e6786_;
                                            phi_13836_ = _e6788_;
                                            phi_13837_ = _e6790_;
                                        } else {
                                            phi_13832_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13833_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13834_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13835_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13836_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13837_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e7087_ = phi_13832_;
                                        let _e7089_ = phi_13833_;
                                        let _e7091_ = phi_13834_;
                                        let _e7093_ = phi_13835_;
                                        let _e7095_ = phi_13836_;
                                        let _e7097_ = phi_13837_;
                                        let _e7100_ = (((_e131_ * _e125_) + _e146_) * 20u);
                                        let _e7102_ = local_89_;
                                        let _e7105_ = local_90_;
                                        let _e7108_ = local_91_;
                                        let _e7111_ = local_92_;
                                        let _e7113_ = (_e111_ & 255u);
                                        let _e7114_ = bitcast<u32>(_e7102_.x);
                                        let _e7115_ = (_e7114_ & 2139095040u);
                                        if (_e7115_ == 2139095040u) {
                                            phi_13857_ = true;
                                        } else {
                                            phi_13857_ = (_e7115_ == 0u);
                                        }
                                        let _e7119_ = phi_13857_;
                                        let _e7122_ = bitcast<u32>(_e7105_.y);
                                        let _e7123_ = (_e7122_ & 2139095040u);
                                        if (_e7123_ == 2139095040u) {
                                            phi_13873_ = true;
                                        } else {
                                            phi_13873_ = (_e7123_ == 0u);
                                        }
                                        let _e7127_ = phi_13873_;
                                        let _e7130_ = bitcast<u32>(_e7108_.z);
                                        let _e7131_ = (_e7130_ & 2139095040u);
                                        if (_e7131_ == 2139095040u) {
                                            phi_13889_ = true;
                                        } else {
                                            phi_13889_ = (_e7131_ == 0u);
                                        }
                                        let _e7135_ = phi_13889_;
                                        let _e7138_ = bitcast<u32>(_e7111_.w);
                                        let _e7139_ = (_e7138_ & 2139095040u);
                                        if (_e7139_ == 2139095040u) {
                                            phi_13905_ = true;
                                        } else {
                                            phi_13905_ = (_e7139_ == 0u);
                                        }
                                        let _e7143_ = phi_13905_;
                                        let _e12060 = subgroupAdd(bitcast<f32>(select(_e7114_, 0u, _e7119_)));
                                        let _e12064 = subgroupAdd(bitcast<f32>(select(_e7122_, 0u, _e7127_)));
                                        let _e12068 = subgroupAdd(bitcast<f32>(select(_e7130_, 0u, _e7135_)));
                                        let _e12072 = subgroupAdd(bitcast<f32>(select(_e7138_, 0u, _e7143_)));
                                        let _e7150_ = (_e93_ == 0u);
                                        if _e7150_ {
                                            phi_13920_ = array<f32, 4>(_e12060, _e12064, _e12068, _e12072);
                                        } else {
                                            phi_13920_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                        }
                                        let _e7153_ = phi_13920_;
                                        let _e7155_ = (_e7113_ < 1024u);
                                        if _e7155_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7113_] = _e7153_[0];
                                        let _e7158_ = (256u + _e7113_);
                                        let _e7159_ = (_e7158_ < 1024u);
                                        if _e7159_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7158_] = _e7153_[1];
                                        let _e7162_ = (512u + _e7113_);
                                        let _e7163_ = (_e7162_ < 1024u);
                                        if _e7163_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7162_] = _e7153_[2];
                                        let _e7166_ = (768u + _e7113_);
                                        let _e7167_ = (_e7166_ < 1024u);
                                        if _e7167_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7166_] = _e7153_[3];
                                        workgroupBarrier();
                                        phi_13953_ = 128u;
                                        loop {
                                            let _e7170_ = phi_13953_;
                                            let _e7171_ = (_e7170_ > 0u);
                                            if _e7171_ {
                                                if (_e7113_ < _e7170_) {
                                                    let _e7173_ = (_e7113_ + _e7170_);
                                                    if (_e7173_ < 1024u) {
                                                    } else {
                                                        phi_20325_ = true;
                                                        break;
                                                    }
                                                    let _e7176_ = scan_scratch[_e7173_];
                                                    if _e7155_ {
                                                    } else {
                                                        phi_20325_ = true;
                                                        break;
                                                    }
                                                    let _e7177_ = scan_scratch[_e7113_];
                                                    scan_scratch[_e7113_] = (_e7177_ + _e7176_);
                                                    let _e7179_ = (256u + _e7173_);
                                                    if (_e7179_ < 1024u) {
                                                    } else {
                                                        phi_20325_ = true;
                                                        break;
                                                    }
                                                    let _e7182_ = scan_scratch[_e7179_];
                                                    if _e7159_ {
                                                    } else {
                                                        phi_20325_ = true;
                                                        break;
                                                    }
                                                    let _e7183_ = scan_scratch[_e7158_];
                                                    scan_scratch[_e7158_] = (_e7183_ + _e7182_);
                                                    let _e7185_ = (512u + _e7173_);
                                                    if (_e7185_ < 1024u) {
                                                    } else {
                                                        phi_20325_ = true;
                                                        break;
                                                    }
                                                    let _e7188_ = scan_scratch[_e7185_];
                                                    if _e7163_ {
                                                    } else {
                                                        phi_20325_ = true;
                                                        break;
                                                    }
                                                    let _e7189_ = scan_scratch[_e7162_];
                                                    scan_scratch[_e7162_] = (_e7189_ + _e7188_);
                                                    let _e7191_ = (768u + _e7173_);
                                                    if (_e7191_ < 1024u) {
                                                    } else {
                                                        phi_20325_ = true;
                                                        break;
                                                    }
                                                    let _e7194_ = scan_scratch[_e7191_];
                                                    if _e7167_ {
                                                    } else {
                                                        phi_20325_ = true;
                                                        break;
                                                    }
                                                    let _e7195_ = scan_scratch[_e7166_];
                                                    scan_scratch[_e7166_] = (_e7195_ + _e7194_);
                                                }
                                                workgroupBarrier();
                                                phi_13954_ = (_e7170_ >> bitcast<u32>(1i));
                                            } else {
                                                phi_13954_ = u32();
                                            }
                                            let _e7200_ = phi_13954_;
                                            phi_13953_ = _e7200_;
                                            phi_20325_ = _e6297_;
                                            if !(_e7171_) {
                                                break;
                                            }
                                        }
                                        let _e7203_ = phi_20325_;
                                        if _e7203_ {
                                            break;
                                        }
                                        let _e7205_ = scan_scratch[0];
                                        let _e7206_ = bitcast<u32>(_e7205_);
                                        let _e7207_ = (_e7206_ & 2139095040u);
                                        if (_e7207_ == 2139095040u) {
                                            phi_14054_ = true;
                                        } else {
                                            phi_14054_ = (_e7207_ == 0u);
                                        }
                                        let _e7211_ = phi_14054_;
                                        let _e7215_ = scan_scratch[256];
                                        let _e7216_ = bitcast<u32>(_e7215_);
                                        let _e7217_ = (_e7216_ & 2139095040u);
                                        if (_e7217_ == 2139095040u) {
                                            phi_14072_ = true;
                                        } else {
                                            phi_14072_ = (_e7217_ == 0u);
                                        }
                                        let _e7221_ = phi_14072_;
                                        let _e7225_ = scan_scratch[512];
                                        let _e7226_ = bitcast<u32>(_e7225_);
                                        let _e7227_ = (_e7226_ & 2139095040u);
                                        if (_e7227_ == 2139095040u) {
                                            phi_14090_ = true;
                                        } else {
                                            phi_14090_ = (_e7227_ == 0u);
                                        }
                                        let _e7231_ = phi_14090_;
                                        let _e7235_ = scan_scratch[768];
                                        let _e7236_ = bitcast<u32>(_e7235_);
                                        let _e7237_ = (_e7236_ & 2139095040u);
                                        if (_e7237_ == 2139095040u) {
                                            phi_14108_ = true;
                                        } else {
                                            phi_14108_ = (_e7237_ == 0u);
                                        }
                                        let _e7241_ = phi_14108_;
                                        workgroupBarrier();
                                        let _e7244_ = (_e111_ == 0u);
                                        if _e7244_ {
                                            let _e7246_ = (_e7100_ < _e107_);
                                            if _e7246_ {
                                                if _e7246_ {
                                                } else {
                                                    break;
                                                }
                                                param_grads.member[_e7100_] = vec4<f32>(bitcast<f32>(select(_e7206_, 0u, _e7211_)), bitcast<f32>(select(_e7216_, 0u, _e7221_)), bitcast<f32>(select(_e7226_, 0u, _e7231_)), bitcast<f32>(select(_e7236_, 0u, _e7241_)));
                                            }
                                        }
                                        let _e7249_ = (_e7100_ + 1u);
                                        let _e7251_ = local_93_;
                                        let _e7254_ = local_94_;
                                        let _e7257_ = local_95_;
                                        let _e7260_ = local_96_;
                                        let _e7262_ = bitcast<u32>(_e7251_.x);
                                        let _e7263_ = (_e7262_ & 2139095040u);
                                        if (_e7263_ == 2139095040u) {
                                            phi_14145_ = true;
                                        } else {
                                            phi_14145_ = (_e7263_ == 0u);
                                        }
                                        let _e7267_ = phi_14145_;
                                        let _e7270_ = bitcast<u32>(_e7254_.y);
                                        let _e7271_ = (_e7270_ & 2139095040u);
                                        if (_e7271_ == 2139095040u) {
                                            phi_14161_ = true;
                                        } else {
                                            phi_14161_ = (_e7271_ == 0u);
                                        }
                                        let _e7275_ = phi_14161_;
                                        let _e7278_ = bitcast<u32>(_e7257_.z);
                                        let _e7279_ = (_e7278_ & 2139095040u);
                                        if (_e7279_ == 2139095040u) {
                                            phi_14177_ = true;
                                        } else {
                                            phi_14177_ = (_e7279_ == 0u);
                                        }
                                        let _e7283_ = phi_14177_;
                                        let _e7286_ = bitcast<u32>(_e7260_.w);
                                        let _e7287_ = (_e7286_ & 2139095040u);
                                        if (_e7287_ == 2139095040u) {
                                            phi_14193_ = true;
                                        } else {
                                            phi_14193_ = (_e7287_ == 0u);
                                        }
                                        let _e7291_ = phi_14193_;
                                        let _e12295 = subgroupAdd(bitcast<f32>(select(_e7262_, 0u, _e7267_)));
                                        let _e12299 = subgroupAdd(bitcast<f32>(select(_e7270_, 0u, _e7275_)));
                                        let _e12303 = subgroupAdd(bitcast<f32>(select(_e7278_, 0u, _e7283_)));
                                        let _e12307 = subgroupAdd(bitcast<f32>(select(_e7286_, 0u, _e7291_)));
                                        if _e7150_ {
                                            phi_14208_ = array<f32, 4>(_e12295, _e12299, _e12303, _e12307);
                                        } else {
                                            phi_14208_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                        }
                                        let _e7300_ = phi_14208_;
                                        if _e7155_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7113_] = _e7300_[0];
                                        if _e7159_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7158_] = _e7300_[1];
                                        if _e7163_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7162_] = _e7300_[2];
                                        if _e7167_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7166_] = _e7300_[3];
                                        workgroupBarrier();
                                        phi_14241_ = 128u;
                                        loop {
                                            let _e7306_ = phi_14241_;
                                            let _e7307_ = (_e7306_ > 0u);
                                            if _e7307_ {
                                                if (_e7113_ < _e7306_) {
                                                    let _e7309_ = (_e7113_ + _e7306_);
                                                    if (_e7309_ < 1024u) {
                                                    } else {
                                                        phi_20455_ = true;
                                                        break;
                                                    }
                                                    let _e7312_ = scan_scratch[_e7309_];
                                                    if _e7155_ {
                                                    } else {
                                                        phi_20455_ = true;
                                                        break;
                                                    }
                                                    let _e7313_ = scan_scratch[_e7113_];
                                                    scan_scratch[_e7113_] = (_e7313_ + _e7312_);
                                                    let _e7315_ = (256u + _e7309_);
                                                    if (_e7315_ < 1024u) {
                                                    } else {
                                                        phi_20455_ = true;
                                                        break;
                                                    }
                                                    let _e7318_ = scan_scratch[_e7315_];
                                                    if _e7159_ {
                                                    } else {
                                                        phi_20455_ = true;
                                                        break;
                                                    }
                                                    let _e7319_ = scan_scratch[_e7158_];
                                                    scan_scratch[_e7158_] = (_e7319_ + _e7318_);
                                                    let _e7321_ = (512u + _e7309_);
                                                    if (_e7321_ < 1024u) {
                                                    } else {
                                                        phi_20455_ = true;
                                                        break;
                                                    }
                                                    let _e7324_ = scan_scratch[_e7321_];
                                                    if _e7163_ {
                                                    } else {
                                                        phi_20455_ = true;
                                                        break;
                                                    }
                                                    let _e7325_ = scan_scratch[_e7162_];
                                                    scan_scratch[_e7162_] = (_e7325_ + _e7324_);
                                                    let _e7327_ = (768u + _e7309_);
                                                    if (_e7327_ < 1024u) {
                                                    } else {
                                                        phi_20455_ = true;
                                                        break;
                                                    }
                                                    let _e7330_ = scan_scratch[_e7327_];
                                                    if _e7167_ {
                                                    } else {
                                                        phi_20455_ = true;
                                                        break;
                                                    }
                                                    let _e7331_ = scan_scratch[_e7166_];
                                                    scan_scratch[_e7166_] = (_e7331_ + _e7330_);
                                                }
                                                workgroupBarrier();
                                                phi_14242_ = (_e7306_ >> bitcast<u32>(1i));
                                            } else {
                                                phi_14242_ = u32();
                                            }
                                            let _e7336_ = phi_14242_;
                                            phi_14241_ = _e7336_;
                                            phi_20455_ = _e7203_;
                                            if !(_e7307_) {
                                                break;
                                            }
                                        }
                                        let _e7339_ = phi_20455_;
                                        if _e7339_ {
                                            break;
                                        }
                                        let _e7340_ = scan_scratch[0];
                                        let _e7341_ = bitcast<u32>(_e7340_);
                                        let _e7342_ = (_e7341_ & 2139095040u);
                                        if (_e7342_ == 2139095040u) {
                                            phi_14342_ = true;
                                        } else {
                                            phi_14342_ = (_e7342_ == 0u);
                                        }
                                        let _e7346_ = phi_14342_;
                                        let _e7349_ = scan_scratch[256];
                                        let _e7350_ = bitcast<u32>(_e7349_);
                                        let _e7351_ = (_e7350_ & 2139095040u);
                                        if (_e7351_ == 2139095040u) {
                                            phi_14360_ = true;
                                        } else {
                                            phi_14360_ = (_e7351_ == 0u);
                                        }
                                        let _e7355_ = phi_14360_;
                                        let _e7358_ = scan_scratch[512];
                                        let _e7359_ = bitcast<u32>(_e7358_);
                                        let _e7360_ = (_e7359_ & 2139095040u);
                                        if (_e7360_ == 2139095040u) {
                                            phi_14378_ = true;
                                        } else {
                                            phi_14378_ = (_e7360_ == 0u);
                                        }
                                        let _e7364_ = phi_14378_;
                                        let _e7367_ = scan_scratch[768];
                                        let _e7368_ = bitcast<u32>(_e7367_);
                                        let _e7369_ = (_e7368_ & 2139095040u);
                                        if (_e7369_ == 2139095040u) {
                                            phi_14396_ = true;
                                        } else {
                                            phi_14396_ = (_e7369_ == 0u);
                                        }
                                        let _e7373_ = phi_14396_;
                                        workgroupBarrier();
                                        if _e7244_ {
                                            let _e7377_ = (_e7249_ < _e107_);
                                            if _e7377_ {
                                                if _e7377_ {
                                                } else {
                                                    break;
                                                }
                                                param_grads.member[_e7249_] = vec4<f32>(bitcast<f32>(select(_e7341_, 0u, _e7346_)), bitcast<f32>(select(_e7350_, 0u, _e7355_)), bitcast<f32>(select(_e7359_, 0u, _e7364_)), bitcast<f32>(select(_e7368_, 0u, _e7373_)));
                                            }
                                        }
                                        if _e285_ {
                                            let _e7380_ = (_e7100_ + 2u);
                                            let _e7382_ = local_97_;
                                            let _e7385_ = local_98_;
                                            let _e7388_ = local_99_;
                                            let _e7391_ = local_100_;
                                            let _e7393_ = bitcast<u32>(_e7382_.x);
                                            let _e7394_ = (_e7393_ & 2139095040u);
                                            if (_e7394_ == 2139095040u) {
                                                phi_14436_ = true;
                                            } else {
                                                phi_14436_ = (_e7394_ == 0u);
                                            }
                                            let _e7398_ = phi_14436_;
                                            let _e7401_ = bitcast<u32>(_e7385_.y);
                                            let _e7402_ = (_e7401_ & 2139095040u);
                                            if (_e7402_ == 2139095040u) {
                                                phi_14452_ = true;
                                            } else {
                                                phi_14452_ = (_e7402_ == 0u);
                                            }
                                            let _e7406_ = phi_14452_;
                                            let _e7409_ = bitcast<u32>(_e7388_.z);
                                            let _e7410_ = (_e7409_ & 2139095040u);
                                            if (_e7410_ == 2139095040u) {
                                                phi_14468_ = true;
                                            } else {
                                                phi_14468_ = (_e7410_ == 0u);
                                            }
                                            let _e7414_ = phi_14468_;
                                            let _e7417_ = bitcast<u32>(_e7391_.w);
                                            let _e7418_ = (_e7417_ & 2139095040u);
                                            if (_e7418_ == 2139095040u) {
                                                phi_14484_ = true;
                                            } else {
                                                phi_14484_ = (_e7418_ == 0u);
                                            }
                                            let _e7422_ = phi_14484_;
                                            let _e12512 = subgroupAdd(bitcast<f32>(select(_e7393_, 0u, _e7398_)));
                                            let _e12516 = subgroupAdd(bitcast<f32>(select(_e7401_, 0u, _e7406_)));
                                            let _e12520 = subgroupAdd(bitcast<f32>(select(_e7409_, 0u, _e7414_)));
                                            let _e12524 = subgroupAdd(bitcast<f32>(select(_e7417_, 0u, _e7422_)));
                                            if _e7150_ {
                                                phi_14499_ = array<f32, 4>(_e12512, _e12516, _e12520, _e12524);
                                            } else {
                                                phi_14499_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e7431_ = phi_14499_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e7431_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e7431_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e7431_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e7431_[3];
                                            workgroupBarrier();
                                            phi_14532_ = 128u;
                                            loop {
                                                let _e7437_ = phi_14532_;
                                                let _e7438_ = (_e7437_ > 0u);
                                                if _e7438_ {
                                                    if (_e7113_ < _e7437_) {
                                                        let _e7440_ = (_e7113_ + _e7437_);
                                                        if (_e7440_ < 1024u) {
                                                        } else {
                                                            phi_20478_ = true;
                                                            break;
                                                        }
                                                        let _e7443_ = scan_scratch[_e7440_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20478_ = true;
                                                            break;
                                                        }
                                                        let _e7444_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e7444_ + _e7443_);
                                                        let _e7446_ = (256u + _e7440_);
                                                        if (_e7446_ < 1024u) {
                                                        } else {
                                                            phi_20478_ = true;
                                                            break;
                                                        }
                                                        let _e7449_ = scan_scratch[_e7446_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20478_ = true;
                                                            break;
                                                        }
                                                        let _e7450_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e7450_ + _e7449_);
                                                        let _e7452_ = (512u + _e7440_);
                                                        if (_e7452_ < 1024u) {
                                                        } else {
                                                            phi_20478_ = true;
                                                            break;
                                                        }
                                                        let _e7455_ = scan_scratch[_e7452_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20478_ = true;
                                                            break;
                                                        }
                                                        let _e7456_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e7456_ + _e7455_);
                                                        let _e7458_ = (768u + _e7440_);
                                                        if (_e7458_ < 1024u) {
                                                        } else {
                                                            phi_20478_ = true;
                                                            break;
                                                        }
                                                        let _e7461_ = scan_scratch[_e7458_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20478_ = true;
                                                            break;
                                                        }
                                                        let _e7462_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e7462_ + _e7461_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14533_ = (_e7437_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14533_ = u32();
                                                }
                                                let _e7467_ = phi_14533_;
                                                phi_14532_ = _e7467_;
                                                phi_20478_ = _e7339_;
                                                if !(_e7438_) {
                                                    break;
                                                }
                                            }
                                            let _e7470_ = phi_20478_;
                                            if _e7470_ {
                                                break;
                                            }
                                            let _e7471_ = scan_scratch[0];
                                            let _e7472_ = bitcast<u32>(_e7471_);
                                            let _e7473_ = (_e7472_ & 2139095040u);
                                            if (_e7473_ == 2139095040u) {
                                                phi_14633_ = true;
                                            } else {
                                                phi_14633_ = (_e7473_ == 0u);
                                            }
                                            let _e7477_ = phi_14633_;
                                            let _e7480_ = scan_scratch[256];
                                            let _e7481_ = bitcast<u32>(_e7480_);
                                            let _e7482_ = (_e7481_ & 2139095040u);
                                            if (_e7482_ == 2139095040u) {
                                                phi_14651_ = true;
                                            } else {
                                                phi_14651_ = (_e7482_ == 0u);
                                            }
                                            let _e7486_ = phi_14651_;
                                            let _e7489_ = scan_scratch[512];
                                            let _e7490_ = bitcast<u32>(_e7489_);
                                            let _e7491_ = (_e7490_ & 2139095040u);
                                            if (_e7491_ == 2139095040u) {
                                                phi_14669_ = true;
                                            } else {
                                                phi_14669_ = (_e7491_ == 0u);
                                            }
                                            let _e7495_ = phi_14669_;
                                            let _e7498_ = scan_scratch[768];
                                            let _e7499_ = bitcast<u32>(_e7498_);
                                            let _e7500_ = (_e7499_ & 2139095040u);
                                            if (_e7500_ == 2139095040u) {
                                                phi_14687_ = true;
                                            } else {
                                                phi_14687_ = (_e7500_ == 0u);
                                            }
                                            let _e7504_ = phi_14687_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e7508_ = (_e7380_ < _e107_);
                                                if _e7508_ {
                                                    if _e7508_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7380_] = vec4<f32>(bitcast<f32>(select(_e7472_, 0u, _e7477_)), bitcast<f32>(select(_e7481_, 0u, _e7486_)), bitcast<f32>(select(_e7490_, 0u, _e7495_)), bitcast<f32>(select(_e7499_, 0u, _e7504_)));
                                                }
                                            }
                                            let _e7511_ = (_e7100_ + 3u);
                                            let _e7513_ = local_101_;
                                            let _e7516_ = local_102_;
                                            let _e7519_ = local_103_;
                                            let _e7522_ = local_104_;
                                            let _e7524_ = bitcast<u32>(_e7513_.x);
                                            let _e7525_ = (_e7524_ & 2139095040u);
                                            if (_e7525_ == 2139095040u) {
                                                phi_14724_ = true;
                                            } else {
                                                phi_14724_ = (_e7525_ == 0u);
                                            }
                                            let _e7529_ = phi_14724_;
                                            let _e7532_ = bitcast<u32>(_e7516_.y);
                                            let _e7533_ = (_e7532_ & 2139095040u);
                                            if (_e7533_ == 2139095040u) {
                                                phi_14740_ = true;
                                            } else {
                                                phi_14740_ = (_e7533_ == 0u);
                                            }
                                            let _e7537_ = phi_14740_;
                                            let _e7540_ = bitcast<u32>(_e7519_.z);
                                            let _e7541_ = (_e7540_ & 2139095040u);
                                            if (_e7541_ == 2139095040u) {
                                                phi_14756_ = true;
                                            } else {
                                                phi_14756_ = (_e7541_ == 0u);
                                            }
                                            let _e7545_ = phi_14756_;
                                            let _e7548_ = bitcast<u32>(_e7522_.w);
                                            let _e7549_ = (_e7548_ & 2139095040u);
                                            if (_e7549_ == 2139095040u) {
                                                phi_14772_ = true;
                                            } else {
                                                phi_14772_ = (_e7549_ == 0u);
                                            }
                                            let _e7553_ = phi_14772_;
                                            let _e12729 = subgroupAdd(bitcast<f32>(select(_e7524_, 0u, _e7529_)));
                                            let _e12733 = subgroupAdd(bitcast<f32>(select(_e7532_, 0u, _e7537_)));
                                            let _e12737 = subgroupAdd(bitcast<f32>(select(_e7540_, 0u, _e7545_)));
                                            let _e12741 = subgroupAdd(bitcast<f32>(select(_e7548_, 0u, _e7553_)));
                                            if _e7150_ {
                                                phi_14787_ = array<f32, 4>(_e12729, _e12733, _e12737, _e12741);
                                            } else {
                                                phi_14787_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e7562_ = phi_14787_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e7562_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e7562_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e7562_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e7562_[3];
                                            workgroupBarrier();
                                            phi_14820_ = 128u;
                                            loop {
                                                let _e7568_ = phi_14820_;
                                                let _e7569_ = (_e7568_ > 0u);
                                                if _e7569_ {
                                                    if (_e7113_ < _e7568_) {
                                                        let _e7571_ = (_e7113_ + _e7568_);
                                                        if (_e7571_ < 1024u) {
                                                        } else {
                                                            phi_20501_ = true;
                                                            break;
                                                        }
                                                        let _e7574_ = scan_scratch[_e7571_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20501_ = true;
                                                            break;
                                                        }
                                                        let _e7575_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e7575_ + _e7574_);
                                                        let _e7577_ = (256u + _e7571_);
                                                        if (_e7577_ < 1024u) {
                                                        } else {
                                                            phi_20501_ = true;
                                                            break;
                                                        }
                                                        let _e7580_ = scan_scratch[_e7577_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20501_ = true;
                                                            break;
                                                        }
                                                        let _e7581_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e7581_ + _e7580_);
                                                        let _e7583_ = (512u + _e7571_);
                                                        if (_e7583_ < 1024u) {
                                                        } else {
                                                            phi_20501_ = true;
                                                            break;
                                                        }
                                                        let _e7586_ = scan_scratch[_e7583_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20501_ = true;
                                                            break;
                                                        }
                                                        let _e7587_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e7587_ + _e7586_);
                                                        let _e7589_ = (768u + _e7571_);
                                                        if (_e7589_ < 1024u) {
                                                        } else {
                                                            phi_20501_ = true;
                                                            break;
                                                        }
                                                        let _e7592_ = scan_scratch[_e7589_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20501_ = true;
                                                            break;
                                                        }
                                                        let _e7593_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e7593_ + _e7592_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14821_ = (_e7568_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14821_ = u32();
                                                }
                                                let _e7598_ = phi_14821_;
                                                phi_14820_ = _e7598_;
                                                phi_20501_ = _e7470_;
                                                if !(_e7569_) {
                                                    break;
                                                }
                                            }
                                            let _e7601_ = phi_20501_;
                                            if _e7601_ {
                                                break;
                                            }
                                            let _e7602_ = scan_scratch[0];
                                            let _e7603_ = bitcast<u32>(_e7602_);
                                            let _e7604_ = (_e7603_ & 2139095040u);
                                            if (_e7604_ == 2139095040u) {
                                                phi_14921_ = true;
                                            } else {
                                                phi_14921_ = (_e7604_ == 0u);
                                            }
                                            let _e7608_ = phi_14921_;
                                            let _e7611_ = scan_scratch[256];
                                            let _e7612_ = bitcast<u32>(_e7611_);
                                            let _e7613_ = (_e7612_ & 2139095040u);
                                            if (_e7613_ == 2139095040u) {
                                                phi_14939_ = true;
                                            } else {
                                                phi_14939_ = (_e7613_ == 0u);
                                            }
                                            let _e7617_ = phi_14939_;
                                            let _e7620_ = scan_scratch[512];
                                            let _e7621_ = bitcast<u32>(_e7620_);
                                            let _e7622_ = (_e7621_ & 2139095040u);
                                            if (_e7622_ == 2139095040u) {
                                                phi_14957_ = true;
                                            } else {
                                                phi_14957_ = (_e7622_ == 0u);
                                            }
                                            let _e7626_ = phi_14957_;
                                            let _e7629_ = scan_scratch[768];
                                            let _e7630_ = bitcast<u32>(_e7629_);
                                            let _e7631_ = (_e7630_ & 2139095040u);
                                            if (_e7631_ == 2139095040u) {
                                                phi_14975_ = true;
                                            } else {
                                                phi_14975_ = (_e7631_ == 0u);
                                            }
                                            let _e7635_ = phi_14975_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e7639_ = (_e7511_ < _e107_);
                                                if _e7639_ {
                                                    if _e7639_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7511_] = vec4<f32>(bitcast<f32>(select(_e7603_, 0u, _e7608_)), bitcast<f32>(select(_e7612_, 0u, _e7617_)), bitcast<f32>(select(_e7621_, 0u, _e7626_)), bitcast<f32>(select(_e7630_, 0u, _e7635_)));
                                                }
                                            }
                                            let _e7642_ = (_e7100_ + 4u);
                                            let _e7644_ = local_105_;
                                            let _e7647_ = local_106_;
                                            let _e7650_ = local_107_;
                                            let _e7653_ = local_108_;
                                            let _e7655_ = bitcast<u32>(_e7644_.x);
                                            let _e7656_ = (_e7655_ & 2139095040u);
                                            if (_e7656_ == 2139095040u) {
                                                phi_15012_ = true;
                                            } else {
                                                phi_15012_ = (_e7656_ == 0u);
                                            }
                                            let _e7660_ = phi_15012_;
                                            let _e7663_ = bitcast<u32>(_e7647_.y);
                                            let _e7664_ = (_e7663_ & 2139095040u);
                                            if (_e7664_ == 2139095040u) {
                                                phi_15028_ = true;
                                            } else {
                                                phi_15028_ = (_e7664_ == 0u);
                                            }
                                            let _e7668_ = phi_15028_;
                                            let _e7671_ = bitcast<u32>(_e7650_.z);
                                            let _e7672_ = (_e7671_ & 2139095040u);
                                            if (_e7672_ == 2139095040u) {
                                                phi_15044_ = true;
                                            } else {
                                                phi_15044_ = (_e7672_ == 0u);
                                            }
                                            let _e7676_ = phi_15044_;
                                            let _e7679_ = bitcast<u32>(_e7653_.w);
                                            let _e7680_ = (_e7679_ & 2139095040u);
                                            if (_e7680_ == 2139095040u) {
                                                phi_15060_ = true;
                                            } else {
                                                phi_15060_ = (_e7680_ == 0u);
                                            }
                                            let _e7684_ = phi_15060_;
                                            let _e12946 = subgroupAdd(bitcast<f32>(select(_e7655_, 0u, _e7660_)));
                                            let _e12950 = subgroupAdd(bitcast<f32>(select(_e7663_, 0u, _e7668_)));
                                            let _e12954 = subgroupAdd(bitcast<f32>(select(_e7671_, 0u, _e7676_)));
                                            let _e12958 = subgroupAdd(bitcast<f32>(select(_e7679_, 0u, _e7684_)));
                                            if _e7150_ {
                                                phi_15075_ = array<f32, 4>(_e12946, _e12950, _e12954, _e12958);
                                            } else {
                                                phi_15075_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e7693_ = phi_15075_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e7693_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e7693_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e7693_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e7693_[3];
                                            workgroupBarrier();
                                            phi_15108_ = 128u;
                                            loop {
                                                let _e7699_ = phi_15108_;
                                                let _e7700_ = (_e7699_ > 0u);
                                                if _e7700_ {
                                                    if (_e7113_ < _e7699_) {
                                                        let _e7702_ = (_e7113_ + _e7699_);
                                                        if (_e7702_ < 1024u) {
                                                        } else {
                                                            phi_20524_ = true;
                                                            break;
                                                        }
                                                        let _e7705_ = scan_scratch[_e7702_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20524_ = true;
                                                            break;
                                                        }
                                                        let _e7706_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e7706_ + _e7705_);
                                                        let _e7708_ = (256u + _e7702_);
                                                        if (_e7708_ < 1024u) {
                                                        } else {
                                                            phi_20524_ = true;
                                                            break;
                                                        }
                                                        let _e7711_ = scan_scratch[_e7708_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20524_ = true;
                                                            break;
                                                        }
                                                        let _e7712_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e7712_ + _e7711_);
                                                        let _e7714_ = (512u + _e7702_);
                                                        if (_e7714_ < 1024u) {
                                                        } else {
                                                            phi_20524_ = true;
                                                            break;
                                                        }
                                                        let _e7717_ = scan_scratch[_e7714_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20524_ = true;
                                                            break;
                                                        }
                                                        let _e7718_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e7718_ + _e7717_);
                                                        let _e7720_ = (768u + _e7702_);
                                                        if (_e7720_ < 1024u) {
                                                        } else {
                                                            phi_20524_ = true;
                                                            break;
                                                        }
                                                        let _e7723_ = scan_scratch[_e7720_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20524_ = true;
                                                            break;
                                                        }
                                                        let _e7724_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e7724_ + _e7723_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15109_ = (_e7699_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15109_ = u32();
                                                }
                                                let _e7729_ = phi_15109_;
                                                phi_15108_ = _e7729_;
                                                phi_20524_ = _e7601_;
                                                if !(_e7700_) {
                                                    break;
                                                }
                                            }
                                            let _e7732_ = phi_20524_;
                                            if _e7732_ {
                                                break;
                                            }
                                            let _e7733_ = scan_scratch[0];
                                            let _e7734_ = bitcast<u32>(_e7733_);
                                            let _e7735_ = (_e7734_ & 2139095040u);
                                            if (_e7735_ == 2139095040u) {
                                                phi_15209_ = true;
                                            } else {
                                                phi_15209_ = (_e7735_ == 0u);
                                            }
                                            let _e7739_ = phi_15209_;
                                            let _e7742_ = scan_scratch[256];
                                            let _e7743_ = bitcast<u32>(_e7742_);
                                            let _e7744_ = (_e7743_ & 2139095040u);
                                            if (_e7744_ == 2139095040u) {
                                                phi_15227_ = true;
                                            } else {
                                                phi_15227_ = (_e7744_ == 0u);
                                            }
                                            let _e7748_ = phi_15227_;
                                            let _e7751_ = scan_scratch[512];
                                            let _e7752_ = bitcast<u32>(_e7751_);
                                            let _e7753_ = (_e7752_ & 2139095040u);
                                            if (_e7753_ == 2139095040u) {
                                                phi_15245_ = true;
                                            } else {
                                                phi_15245_ = (_e7753_ == 0u);
                                            }
                                            let _e7757_ = phi_15245_;
                                            let _e7760_ = scan_scratch[768];
                                            let _e7761_ = bitcast<u32>(_e7760_);
                                            let _e7762_ = (_e7761_ & 2139095040u);
                                            if (_e7762_ == 2139095040u) {
                                                phi_15263_ = true;
                                            } else {
                                                phi_15263_ = (_e7762_ == 0u);
                                            }
                                            let _e7766_ = phi_15263_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e7770_ = (_e7642_ < _e107_);
                                                if _e7770_ {
                                                    if _e7770_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7642_] = vec4<f32>(bitcast<f32>(select(_e7734_, 0u, _e7739_)), bitcast<f32>(select(_e7743_, 0u, _e7748_)), bitcast<f32>(select(_e7752_, 0u, _e7757_)), bitcast<f32>(select(_e7761_, 0u, _e7766_)));
                                                }
                                            }
                                            phi_20560_ = _e7732_;
                                        } else {
                                            phi_20560_ = _e7339_;
                                        }
                                        let _e7774_ = phi_20560_;
                                        if (_e288_ != 2u) {
                                            let _e7776_ = (_e7100_ + 5u);
                                            let _e7781_ = bitcast<u32>(_e4149_.x);
                                            let _e7782_ = (_e7781_ & 2139095040u);
                                            if (_e7782_ == 2139095040u) {
                                                phi_15304_ = true;
                                            } else {
                                                phi_15304_ = (_e7782_ == 0u);
                                            }
                                            let _e7786_ = phi_15304_;
                                            let _e7789_ = bitcast<u32>(_e4149_.y);
                                            let _e7790_ = (_e7789_ & 2139095040u);
                                            if (_e7790_ == 2139095040u) {
                                                phi_15320_ = true;
                                            } else {
                                                phi_15320_ = (_e7790_ == 0u);
                                            }
                                            let _e7794_ = phi_15320_;
                                            let _e7797_ = bitcast<u32>(_e4149_.z);
                                            let _e7798_ = (_e7797_ & 2139095040u);
                                            if (_e7798_ == 2139095040u) {
                                                phi_15336_ = true;
                                            } else {
                                                phi_15336_ = (_e7798_ == 0u);
                                            }
                                            let _e7802_ = phi_15336_;
                                            let _e7805_ = bitcast<u32>(_e4149_.w);
                                            let _e7806_ = (_e7805_ & 2139095040u);
                                            if (_e7806_ == 2139095040u) {
                                                phi_15352_ = true;
                                            } else {
                                                phi_15352_ = (_e7806_ == 0u);
                                            }
                                            let _e7810_ = phi_15352_;
                                            let _e13162 = subgroupAdd(bitcast<f32>(select(_e7781_, 0u, _e7786_)));
                                            let _e13166 = subgroupAdd(bitcast<f32>(select(_e7789_, 0u, _e7794_)));
                                            let _e13170 = subgroupAdd(bitcast<f32>(select(_e7797_, 0u, _e7802_)));
                                            let _e13174 = subgroupAdd(bitcast<f32>(select(_e7805_, 0u, _e7810_)));
                                            if _e7150_ {
                                                phi_15367_ = array<f32, 4>(_e13162, _e13166, _e13170, _e13174);
                                            } else {
                                                phi_15367_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e7819_ = phi_15367_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e7819_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e7819_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e7819_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e7819_[3];
                                            workgroupBarrier();
                                            phi_15400_ = 128u;
                                            loop {
                                                let _e7825_ = phi_15400_;
                                                let _e7826_ = (_e7825_ > 0u);
                                                if _e7826_ {
                                                    if (_e7113_ < _e7825_) {
                                                        let _e7828_ = (_e7113_ + _e7825_);
                                                        if (_e7828_ < 1024u) {
                                                        } else {
                                                            phi_20547_ = true;
                                                            break;
                                                        }
                                                        let _e7831_ = scan_scratch[_e7828_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20547_ = true;
                                                            break;
                                                        }
                                                        let _e7832_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e7832_ + _e7831_);
                                                        let _e7834_ = (256u + _e7828_);
                                                        if (_e7834_ < 1024u) {
                                                        } else {
                                                            phi_20547_ = true;
                                                            break;
                                                        }
                                                        let _e7837_ = scan_scratch[_e7834_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20547_ = true;
                                                            break;
                                                        }
                                                        let _e7838_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e7838_ + _e7837_);
                                                        let _e7840_ = (512u + _e7828_);
                                                        if (_e7840_ < 1024u) {
                                                        } else {
                                                            phi_20547_ = true;
                                                            break;
                                                        }
                                                        let _e7843_ = scan_scratch[_e7840_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20547_ = true;
                                                            break;
                                                        }
                                                        let _e7844_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e7844_ + _e7843_);
                                                        let _e7846_ = (768u + _e7828_);
                                                        if (_e7846_ < 1024u) {
                                                        } else {
                                                            phi_20547_ = true;
                                                            break;
                                                        }
                                                        let _e7849_ = scan_scratch[_e7846_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20547_ = true;
                                                            break;
                                                        }
                                                        let _e7850_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e7850_ + _e7849_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15401_ = (_e7825_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15401_ = u32();
                                                }
                                                let _e7855_ = phi_15401_;
                                                phi_15400_ = _e7855_;
                                                phi_20547_ = _e7774_;
                                                if !(_e7826_) {
                                                    break;
                                                }
                                            }
                                            let _e7858_ = phi_20547_;
                                            if _e7858_ {
                                                break;
                                            }
                                            let _e7859_ = scan_scratch[0];
                                            let _e7860_ = bitcast<u32>(_e7859_);
                                            let _e7861_ = (_e7860_ & 2139095040u);
                                            if (_e7861_ == 2139095040u) {
                                                phi_15501_ = true;
                                            } else {
                                                phi_15501_ = (_e7861_ == 0u);
                                            }
                                            let _e7865_ = phi_15501_;
                                            let _e7868_ = scan_scratch[256];
                                            let _e7869_ = bitcast<u32>(_e7868_);
                                            let _e7870_ = (_e7869_ & 2139095040u);
                                            if (_e7870_ == 2139095040u) {
                                                phi_15519_ = true;
                                            } else {
                                                phi_15519_ = (_e7870_ == 0u);
                                            }
                                            let _e7874_ = phi_15519_;
                                            let _e7877_ = scan_scratch[512];
                                            let _e7878_ = bitcast<u32>(_e7877_);
                                            let _e7879_ = (_e7878_ & 2139095040u);
                                            if (_e7879_ == 2139095040u) {
                                                phi_15537_ = true;
                                            } else {
                                                phi_15537_ = (_e7879_ == 0u);
                                            }
                                            let _e7883_ = phi_15537_;
                                            let _e7886_ = scan_scratch[768];
                                            let _e7887_ = bitcast<u32>(_e7886_);
                                            let _e7888_ = (_e7887_ & 2139095040u);
                                            if (_e7888_ == 2139095040u) {
                                                phi_15555_ = true;
                                            } else {
                                                phi_15555_ = (_e7888_ == 0u);
                                            }
                                            let _e7892_ = phi_15555_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e7896_ = (_e7776_ < _e107_);
                                                if _e7896_ {
                                                    if _e7896_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7776_] = vec4<f32>(bitcast<f32>(select(_e7860_, 0u, _e7865_)), bitcast<f32>(select(_e7869_, 0u, _e7874_)), bitcast<f32>(select(_e7878_, 0u, _e7883_)), bitcast<f32>(select(_e7887_, 0u, _e7892_)));
                                                }
                                            }
                                            let _e7899_ = (_e7100_ + 6u);
                                            let _e7904_ = bitcast<u32>(_e4147_.x);
                                            let _e7905_ = (_e7904_ & 2139095040u);
                                            if (_e7905_ == 2139095040u) {
                                                phi_15592_ = true;
                                            } else {
                                                phi_15592_ = (_e7905_ == 0u);
                                            }
                                            let _e7909_ = phi_15592_;
                                            let _e7912_ = bitcast<u32>(_e4147_.y);
                                            let _e7913_ = (_e7912_ & 2139095040u);
                                            if (_e7913_ == 2139095040u) {
                                                phi_15608_ = true;
                                            } else {
                                                phi_15608_ = (_e7913_ == 0u);
                                            }
                                            let _e7917_ = phi_15608_;
                                            let _e7920_ = bitcast<u32>(_e4147_.z);
                                            let _e7921_ = (_e7920_ & 2139095040u);
                                            if (_e7921_ == 2139095040u) {
                                                phi_15624_ = true;
                                            } else {
                                                phi_15624_ = (_e7921_ == 0u);
                                            }
                                            let _e7925_ = phi_15624_;
                                            let _e7928_ = bitcast<u32>(_e4147_.w);
                                            let _e7929_ = (_e7928_ & 2139095040u);
                                            if (_e7929_ == 2139095040u) {
                                                phi_15640_ = true;
                                            } else {
                                                phi_15640_ = (_e7929_ == 0u);
                                            }
                                            let _e7933_ = phi_15640_;
                                            let _e13375 = subgroupAdd(bitcast<f32>(select(_e7904_, 0u, _e7909_)));
                                            let _e13379 = subgroupAdd(bitcast<f32>(select(_e7912_, 0u, _e7917_)));
                                            let _e13383 = subgroupAdd(bitcast<f32>(select(_e7920_, 0u, _e7925_)));
                                            let _e13387 = subgroupAdd(bitcast<f32>(select(_e7928_, 0u, _e7933_)));
                                            if _e7150_ {
                                                phi_15655_ = array<f32, 4>(_e13375, _e13379, _e13383, _e13387);
                                            } else {
                                                phi_15655_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e7942_ = phi_15655_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e7942_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e7942_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e7942_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e7942_[3];
                                            workgroupBarrier();
                                            phi_15688_ = 128u;
                                            loop {
                                                let _e7948_ = phi_15688_;
                                                let _e7949_ = (_e7948_ > 0u);
                                                if _e7949_ {
                                                    if (_e7113_ < _e7948_) {
                                                        let _e7951_ = (_e7113_ + _e7948_);
                                                        if (_e7951_ < 1024u) {
                                                        } else {
                                                            phi_20571_ = true;
                                                            break;
                                                        }
                                                        let _e7954_ = scan_scratch[_e7951_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20571_ = true;
                                                            break;
                                                        }
                                                        let _e7955_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e7955_ + _e7954_);
                                                        let _e7957_ = (256u + _e7951_);
                                                        if (_e7957_ < 1024u) {
                                                        } else {
                                                            phi_20571_ = true;
                                                            break;
                                                        }
                                                        let _e7960_ = scan_scratch[_e7957_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20571_ = true;
                                                            break;
                                                        }
                                                        let _e7961_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e7961_ + _e7960_);
                                                        let _e7963_ = (512u + _e7951_);
                                                        if (_e7963_ < 1024u) {
                                                        } else {
                                                            phi_20571_ = true;
                                                            break;
                                                        }
                                                        let _e7966_ = scan_scratch[_e7963_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20571_ = true;
                                                            break;
                                                        }
                                                        let _e7967_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e7967_ + _e7966_);
                                                        let _e7969_ = (768u + _e7951_);
                                                        if (_e7969_ < 1024u) {
                                                        } else {
                                                            phi_20571_ = true;
                                                            break;
                                                        }
                                                        let _e7972_ = scan_scratch[_e7969_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20571_ = true;
                                                            break;
                                                        }
                                                        let _e7973_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e7973_ + _e7972_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15689_ = (_e7948_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15689_ = u32();
                                                }
                                                let _e7978_ = phi_15689_;
                                                phi_15688_ = _e7978_;
                                                phi_20571_ = _e7858_;
                                                if !(_e7949_) {
                                                    break;
                                                }
                                            }
                                            let _e7981_ = phi_20571_;
                                            if _e7981_ {
                                                break;
                                            }
                                            let _e7982_ = scan_scratch[0];
                                            let _e7983_ = bitcast<u32>(_e7982_);
                                            let _e7984_ = (_e7983_ & 2139095040u);
                                            if (_e7984_ == 2139095040u) {
                                                phi_15789_ = true;
                                            } else {
                                                phi_15789_ = (_e7984_ == 0u);
                                            }
                                            let _e7988_ = phi_15789_;
                                            let _e7991_ = scan_scratch[256];
                                            let _e7992_ = bitcast<u32>(_e7991_);
                                            let _e7993_ = (_e7992_ & 2139095040u);
                                            if (_e7993_ == 2139095040u) {
                                                phi_15807_ = true;
                                            } else {
                                                phi_15807_ = (_e7993_ == 0u);
                                            }
                                            let _e7997_ = phi_15807_;
                                            let _e8000_ = scan_scratch[512];
                                            let _e8001_ = bitcast<u32>(_e8000_);
                                            let _e8002_ = (_e8001_ & 2139095040u);
                                            if (_e8002_ == 2139095040u) {
                                                phi_15825_ = true;
                                            } else {
                                                phi_15825_ = (_e8002_ == 0u);
                                            }
                                            let _e8006_ = phi_15825_;
                                            let _e8009_ = scan_scratch[768];
                                            let _e8010_ = bitcast<u32>(_e8009_);
                                            let _e8011_ = (_e8010_ & 2139095040u);
                                            if (_e8011_ == 2139095040u) {
                                                phi_15843_ = true;
                                            } else {
                                                phi_15843_ = (_e8011_ == 0u);
                                            }
                                            let _e8015_ = phi_15843_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e8019_ = (_e7899_ < _e107_);
                                                if _e8019_ {
                                                    if _e8019_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7899_] = vec4<f32>(bitcast<f32>(select(_e7983_, 0u, _e7988_)), bitcast<f32>(select(_e7992_, 0u, _e7997_)), bitcast<f32>(select(_e8001_, 0u, _e8006_)), bitcast<f32>(select(_e8010_, 0u, _e8015_)));
                                                }
                                            }
                                            let _e8022_ = (_e7100_ + 7u);
                                            let _e8027_ = bitcast<u32>(_e4145_.x);
                                            let _e8028_ = (_e8027_ & 2139095040u);
                                            if (_e8028_ == 2139095040u) {
                                                phi_15880_ = true;
                                            } else {
                                                phi_15880_ = (_e8028_ == 0u);
                                            }
                                            let _e8032_ = phi_15880_;
                                            let _e8035_ = bitcast<u32>(_e4145_.y);
                                            let _e8036_ = (_e8035_ & 2139095040u);
                                            if (_e8036_ == 2139095040u) {
                                                phi_15896_ = true;
                                            } else {
                                                phi_15896_ = (_e8036_ == 0u);
                                            }
                                            let _e8040_ = phi_15896_;
                                            let _e8043_ = bitcast<u32>(_e4145_.z);
                                            let _e8044_ = (_e8043_ & 2139095040u);
                                            if (_e8044_ == 2139095040u) {
                                                phi_15912_ = true;
                                            } else {
                                                phi_15912_ = (_e8044_ == 0u);
                                            }
                                            let _e8048_ = phi_15912_;
                                            let _e8051_ = bitcast<u32>(_e4145_.w);
                                            let _e8052_ = (_e8051_ & 2139095040u);
                                            if (_e8052_ == 2139095040u) {
                                                phi_15928_ = true;
                                            } else {
                                                phi_15928_ = (_e8052_ == 0u);
                                            }
                                            let _e8056_ = phi_15928_;
                                            let _e13588 = subgroupAdd(bitcast<f32>(select(_e8027_, 0u, _e8032_)));
                                            let _e13592 = subgroupAdd(bitcast<f32>(select(_e8035_, 0u, _e8040_)));
                                            let _e13596 = subgroupAdd(bitcast<f32>(select(_e8043_, 0u, _e8048_)));
                                            let _e13600 = subgroupAdd(bitcast<f32>(select(_e8051_, 0u, _e8056_)));
                                            if _e7150_ {
                                                phi_15943_ = array<f32, 4>(_e13588, _e13592, _e13596, _e13600);
                                            } else {
                                                phi_15943_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8065_ = phi_15943_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e8065_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e8065_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e8065_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e8065_[3];
                                            workgroupBarrier();
                                            phi_15976_ = 128u;
                                            loop {
                                                let _e8071_ = phi_15976_;
                                                let _e8072_ = (_e8071_ > 0u);
                                                if _e8072_ {
                                                    if (_e7113_ < _e8071_) {
                                                        let _e8074_ = (_e7113_ + _e8071_);
                                                        if (_e8074_ < 1024u) {
                                                        } else {
                                                            phi_20594_ = true;
                                                            break;
                                                        }
                                                        let _e8077_ = scan_scratch[_e8074_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20594_ = true;
                                                            break;
                                                        }
                                                        let _e8078_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e8078_ + _e8077_);
                                                        let _e8080_ = (256u + _e8074_);
                                                        if (_e8080_ < 1024u) {
                                                        } else {
                                                            phi_20594_ = true;
                                                            break;
                                                        }
                                                        let _e8083_ = scan_scratch[_e8080_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20594_ = true;
                                                            break;
                                                        }
                                                        let _e8084_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e8084_ + _e8083_);
                                                        let _e8086_ = (512u + _e8074_);
                                                        if (_e8086_ < 1024u) {
                                                        } else {
                                                            phi_20594_ = true;
                                                            break;
                                                        }
                                                        let _e8089_ = scan_scratch[_e8086_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20594_ = true;
                                                            break;
                                                        }
                                                        let _e8090_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e8090_ + _e8089_);
                                                        let _e8092_ = (768u + _e8074_);
                                                        if (_e8092_ < 1024u) {
                                                        } else {
                                                            phi_20594_ = true;
                                                            break;
                                                        }
                                                        let _e8095_ = scan_scratch[_e8092_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20594_ = true;
                                                            break;
                                                        }
                                                        let _e8096_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e8096_ + _e8095_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15977_ = (_e8071_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15977_ = u32();
                                                }
                                                let _e8101_ = phi_15977_;
                                                phi_15976_ = _e8101_;
                                                phi_20594_ = _e7981_;
                                                if !(_e8072_) {
                                                    break;
                                                }
                                            }
                                            let _e8104_ = phi_20594_;
                                            if _e8104_ {
                                                break;
                                            }
                                            let _e8105_ = scan_scratch[0];
                                            let _e8106_ = bitcast<u32>(_e8105_);
                                            let _e8107_ = (_e8106_ & 2139095040u);
                                            if (_e8107_ == 2139095040u) {
                                                phi_16077_ = true;
                                            } else {
                                                phi_16077_ = (_e8107_ == 0u);
                                            }
                                            let _e8111_ = phi_16077_;
                                            let _e8114_ = scan_scratch[256];
                                            let _e8115_ = bitcast<u32>(_e8114_);
                                            let _e8116_ = (_e8115_ & 2139095040u);
                                            if (_e8116_ == 2139095040u) {
                                                phi_16095_ = true;
                                            } else {
                                                phi_16095_ = (_e8116_ == 0u);
                                            }
                                            let _e8120_ = phi_16095_;
                                            let _e8123_ = scan_scratch[512];
                                            let _e8124_ = bitcast<u32>(_e8123_);
                                            let _e8125_ = (_e8124_ & 2139095040u);
                                            if (_e8125_ == 2139095040u) {
                                                phi_16113_ = true;
                                            } else {
                                                phi_16113_ = (_e8125_ == 0u);
                                            }
                                            let _e8129_ = phi_16113_;
                                            let _e8132_ = scan_scratch[768];
                                            let _e8133_ = bitcast<u32>(_e8132_);
                                            let _e8134_ = (_e8133_ & 2139095040u);
                                            if (_e8134_ == 2139095040u) {
                                                phi_16131_ = true;
                                            } else {
                                                phi_16131_ = (_e8134_ == 0u);
                                            }
                                            let _e8138_ = phi_16131_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e8142_ = (_e8022_ < _e107_);
                                                if _e8142_ {
                                                    if _e8142_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8022_] = vec4<f32>(bitcast<f32>(select(_e8106_, 0u, _e8111_)), bitcast<f32>(select(_e8115_, 0u, _e8120_)), bitcast<f32>(select(_e8124_, 0u, _e8129_)), bitcast<f32>(select(_e8133_, 0u, _e8138_)));
                                                }
                                            }
                                            let _e8146_ = (_e7100_ + 8u);
                                            let _e8151_ = bitcast<u32>(_e4153_[0].x);
                                            let _e8152_ = (_e8151_ & 2139095040u);
                                            if (_e8152_ == 2139095040u) {
                                                phi_16169_ = true;
                                            } else {
                                                phi_16169_ = (_e8152_ == 0u);
                                            }
                                            let _e8156_ = phi_16169_;
                                            let _e8159_ = bitcast<u32>(_e4153_[0].y);
                                            let _e8160_ = (_e8159_ & 2139095040u);
                                            if (_e8160_ == 2139095040u) {
                                                phi_16185_ = true;
                                            } else {
                                                phi_16185_ = (_e8160_ == 0u);
                                            }
                                            let _e8164_ = phi_16185_;
                                            let _e8167_ = bitcast<u32>(_e4153_[0].z);
                                            let _e8168_ = (_e8167_ & 2139095040u);
                                            if (_e8168_ == 2139095040u) {
                                                phi_16201_ = true;
                                            } else {
                                                phi_16201_ = (_e8168_ == 0u);
                                            }
                                            let _e8172_ = phi_16201_;
                                            let _e8175_ = bitcast<u32>(_e4153_[0].w);
                                            let _e8176_ = (_e8175_ & 2139095040u);
                                            if (_e8176_ == 2139095040u) {
                                                phi_16217_ = true;
                                            } else {
                                                phi_16217_ = (_e8176_ == 0u);
                                            }
                                            let _e8180_ = phi_16217_;
                                            let _e13805 = subgroupAdd(bitcast<f32>(select(_e8151_, 0u, _e8156_)));
                                            let _e13809 = subgroupAdd(bitcast<f32>(select(_e8159_, 0u, _e8164_)));
                                            let _e13813 = subgroupAdd(bitcast<f32>(select(_e8167_, 0u, _e8172_)));
                                            let _e13817 = subgroupAdd(bitcast<f32>(select(_e8175_, 0u, _e8180_)));
                                            if _e7150_ {
                                                phi_16232_ = array<f32, 4>(_e13805, _e13809, _e13813, _e13817);
                                            } else {
                                                phi_16232_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8189_ = phi_16232_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e8189_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e8189_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e8189_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e8189_[3];
                                            workgroupBarrier();
                                            phi_16265_ = 128u;
                                            loop {
                                                let _e8195_ = phi_16265_;
                                                let _e8196_ = (_e8195_ > 0u);
                                                if _e8196_ {
                                                    if (_e7113_ < _e8195_) {
                                                        let _e8198_ = (_e7113_ + _e8195_);
                                                        if (_e8198_ < 1024u) {
                                                        } else {
                                                            phi_20617_ = true;
                                                            break;
                                                        }
                                                        let _e8201_ = scan_scratch[_e8198_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20617_ = true;
                                                            break;
                                                        }
                                                        let _e8202_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e8202_ + _e8201_);
                                                        let _e8204_ = (256u + _e8198_);
                                                        if (_e8204_ < 1024u) {
                                                        } else {
                                                            phi_20617_ = true;
                                                            break;
                                                        }
                                                        let _e8207_ = scan_scratch[_e8204_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20617_ = true;
                                                            break;
                                                        }
                                                        let _e8208_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e8208_ + _e8207_);
                                                        let _e8210_ = (512u + _e8198_);
                                                        if (_e8210_ < 1024u) {
                                                        } else {
                                                            phi_20617_ = true;
                                                            break;
                                                        }
                                                        let _e8213_ = scan_scratch[_e8210_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20617_ = true;
                                                            break;
                                                        }
                                                        let _e8214_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e8214_ + _e8213_);
                                                        let _e8216_ = (768u + _e8198_);
                                                        if (_e8216_ < 1024u) {
                                                        } else {
                                                            phi_20617_ = true;
                                                            break;
                                                        }
                                                        let _e8219_ = scan_scratch[_e8216_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20617_ = true;
                                                            break;
                                                        }
                                                        let _e8220_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e8220_ + _e8219_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16266_ = (_e8195_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16266_ = u32();
                                                }
                                                let _e8225_ = phi_16266_;
                                                phi_16265_ = _e8225_;
                                                phi_20617_ = _e8104_;
                                                if !(_e8196_) {
                                                    break;
                                                }
                                            }
                                            let _e8228_ = phi_20617_;
                                            if _e8228_ {
                                                break;
                                            }
                                            let _e8229_ = scan_scratch[0];
                                            let _e8230_ = bitcast<u32>(_e8229_);
                                            let _e8231_ = (_e8230_ & 2139095040u);
                                            if (_e8231_ == 2139095040u) {
                                                phi_16366_ = true;
                                            } else {
                                                phi_16366_ = (_e8231_ == 0u);
                                            }
                                            let _e8235_ = phi_16366_;
                                            let _e8238_ = scan_scratch[256];
                                            let _e8239_ = bitcast<u32>(_e8238_);
                                            let _e8240_ = (_e8239_ & 2139095040u);
                                            if (_e8240_ == 2139095040u) {
                                                phi_16384_ = true;
                                            } else {
                                                phi_16384_ = (_e8240_ == 0u);
                                            }
                                            let _e8244_ = phi_16384_;
                                            let _e8247_ = scan_scratch[512];
                                            let _e8248_ = bitcast<u32>(_e8247_);
                                            let _e8249_ = (_e8248_ & 2139095040u);
                                            if (_e8249_ == 2139095040u) {
                                                phi_16402_ = true;
                                            } else {
                                                phi_16402_ = (_e8249_ == 0u);
                                            }
                                            let _e8253_ = phi_16402_;
                                            let _e8256_ = scan_scratch[768];
                                            let _e8257_ = bitcast<u32>(_e8256_);
                                            let _e8258_ = (_e8257_ & 2139095040u);
                                            if (_e8258_ == 2139095040u) {
                                                phi_16420_ = true;
                                            } else {
                                                phi_16420_ = (_e8258_ == 0u);
                                            }
                                            let _e8262_ = phi_16420_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e8266_ = (_e8146_ < _e107_);
                                                if _e8266_ {
                                                    if _e8266_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8146_] = vec4<f32>(bitcast<f32>(select(_e8230_, 0u, _e8235_)), bitcast<f32>(select(_e8239_, 0u, _e8244_)), bitcast<f32>(select(_e8248_, 0u, _e8253_)), bitcast<f32>(select(_e8257_, 0u, _e8262_)));
                                                }
                                            }
                                            let _e8270_ = (_e7100_ + 9u);
                                            let _e8275_ = bitcast<u32>(_e4153_[1].x);
                                            let _e8276_ = (_e8275_ & 2139095040u);
                                            if (_e8276_ == 2139095040u) {
                                                phi_16458_ = true;
                                            } else {
                                                phi_16458_ = (_e8276_ == 0u);
                                            }
                                            let _e8280_ = phi_16458_;
                                            let _e8283_ = bitcast<u32>(_e4153_[1].y);
                                            let _e8284_ = (_e8283_ & 2139095040u);
                                            if (_e8284_ == 2139095040u) {
                                                phi_16474_ = true;
                                            } else {
                                                phi_16474_ = (_e8284_ == 0u);
                                            }
                                            let _e8288_ = phi_16474_;
                                            let _e8291_ = bitcast<u32>(_e4153_[1].z);
                                            let _e8292_ = (_e8291_ & 2139095040u);
                                            if (_e8292_ == 2139095040u) {
                                                phi_16490_ = true;
                                            } else {
                                                phi_16490_ = (_e8292_ == 0u);
                                            }
                                            let _e8296_ = phi_16490_;
                                            let _e8299_ = bitcast<u32>(_e4153_[1].w);
                                            let _e8300_ = (_e8299_ & 2139095040u);
                                            if (_e8300_ == 2139095040u) {
                                                phi_16506_ = true;
                                            } else {
                                                phi_16506_ = (_e8300_ == 0u);
                                            }
                                            let _e8304_ = phi_16506_;
                                            let _e14022 = subgroupAdd(bitcast<f32>(select(_e8275_, 0u, _e8280_)));
                                            let _e14026 = subgroupAdd(bitcast<f32>(select(_e8283_, 0u, _e8288_)));
                                            let _e14030 = subgroupAdd(bitcast<f32>(select(_e8291_, 0u, _e8296_)));
                                            let _e14034 = subgroupAdd(bitcast<f32>(select(_e8299_, 0u, _e8304_)));
                                            if _e7150_ {
                                                phi_16521_ = array<f32, 4>(_e14022, _e14026, _e14030, _e14034);
                                            } else {
                                                phi_16521_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8313_ = phi_16521_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e8313_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e8313_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e8313_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e8313_[3];
                                            workgroupBarrier();
                                            phi_16554_ = 128u;
                                            loop {
                                                let _e8319_ = phi_16554_;
                                                let _e8320_ = (_e8319_ > 0u);
                                                if _e8320_ {
                                                    if (_e7113_ < _e8319_) {
                                                        let _e8322_ = (_e7113_ + _e8319_);
                                                        if (_e8322_ < 1024u) {
                                                        } else {
                                                            phi_20640_ = true;
                                                            break;
                                                        }
                                                        let _e8325_ = scan_scratch[_e8322_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20640_ = true;
                                                            break;
                                                        }
                                                        let _e8326_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e8326_ + _e8325_);
                                                        let _e8328_ = (256u + _e8322_);
                                                        if (_e8328_ < 1024u) {
                                                        } else {
                                                            phi_20640_ = true;
                                                            break;
                                                        }
                                                        let _e8331_ = scan_scratch[_e8328_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20640_ = true;
                                                            break;
                                                        }
                                                        let _e8332_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e8332_ + _e8331_);
                                                        let _e8334_ = (512u + _e8322_);
                                                        if (_e8334_ < 1024u) {
                                                        } else {
                                                            phi_20640_ = true;
                                                            break;
                                                        }
                                                        let _e8337_ = scan_scratch[_e8334_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20640_ = true;
                                                            break;
                                                        }
                                                        let _e8338_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e8338_ + _e8337_);
                                                        let _e8340_ = (768u + _e8322_);
                                                        if (_e8340_ < 1024u) {
                                                        } else {
                                                            phi_20640_ = true;
                                                            break;
                                                        }
                                                        let _e8343_ = scan_scratch[_e8340_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20640_ = true;
                                                            break;
                                                        }
                                                        let _e8344_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e8344_ + _e8343_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16555_ = (_e8319_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16555_ = u32();
                                                }
                                                let _e8349_ = phi_16555_;
                                                phi_16554_ = _e8349_;
                                                phi_20640_ = _e8228_;
                                                if !(_e8320_) {
                                                    break;
                                                }
                                            }
                                            let _e8352_ = phi_20640_;
                                            if _e8352_ {
                                                break;
                                            }
                                            let _e8353_ = scan_scratch[0];
                                            let _e8354_ = bitcast<u32>(_e8353_);
                                            let _e8355_ = (_e8354_ & 2139095040u);
                                            if (_e8355_ == 2139095040u) {
                                                phi_16655_ = true;
                                            } else {
                                                phi_16655_ = (_e8355_ == 0u);
                                            }
                                            let _e8359_ = phi_16655_;
                                            let _e8362_ = scan_scratch[256];
                                            let _e8363_ = bitcast<u32>(_e8362_);
                                            let _e8364_ = (_e8363_ & 2139095040u);
                                            if (_e8364_ == 2139095040u) {
                                                phi_16673_ = true;
                                            } else {
                                                phi_16673_ = (_e8364_ == 0u);
                                            }
                                            let _e8368_ = phi_16673_;
                                            let _e8371_ = scan_scratch[512];
                                            let _e8372_ = bitcast<u32>(_e8371_);
                                            let _e8373_ = (_e8372_ & 2139095040u);
                                            if (_e8373_ == 2139095040u) {
                                                phi_16691_ = true;
                                            } else {
                                                phi_16691_ = (_e8373_ == 0u);
                                            }
                                            let _e8377_ = phi_16691_;
                                            let _e8380_ = scan_scratch[768];
                                            let _e8381_ = bitcast<u32>(_e8380_);
                                            let _e8382_ = (_e8381_ & 2139095040u);
                                            if (_e8382_ == 2139095040u) {
                                                phi_16709_ = true;
                                            } else {
                                                phi_16709_ = (_e8382_ == 0u);
                                            }
                                            let _e8386_ = phi_16709_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e8390_ = (_e8270_ < _e107_);
                                                if _e8390_ {
                                                    if _e8390_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8270_] = vec4<f32>(bitcast<f32>(select(_e8354_, 0u, _e8359_)), bitcast<f32>(select(_e8363_, 0u, _e8368_)), bitcast<f32>(select(_e8372_, 0u, _e8377_)), bitcast<f32>(select(_e8381_, 0u, _e8386_)));
                                                }
                                            }
                                            let _e8394_ = (_e7100_ + 10u);
                                            let _e8399_ = bitcast<u32>(_e4153_[2].x);
                                            let _e8400_ = (_e8399_ & 2139095040u);
                                            if (_e8400_ == 2139095040u) {
                                                phi_16747_ = true;
                                            } else {
                                                phi_16747_ = (_e8400_ == 0u);
                                            }
                                            let _e8404_ = phi_16747_;
                                            let _e8407_ = bitcast<u32>(_e4153_[2].y);
                                            let _e8408_ = (_e8407_ & 2139095040u);
                                            if (_e8408_ == 2139095040u) {
                                                phi_16763_ = true;
                                            } else {
                                                phi_16763_ = (_e8408_ == 0u);
                                            }
                                            let _e8412_ = phi_16763_;
                                            let _e8415_ = bitcast<u32>(_e4153_[2].z);
                                            let _e8416_ = (_e8415_ & 2139095040u);
                                            if (_e8416_ == 2139095040u) {
                                                phi_16779_ = true;
                                            } else {
                                                phi_16779_ = (_e8416_ == 0u);
                                            }
                                            let _e8420_ = phi_16779_;
                                            let _e8423_ = bitcast<u32>(_e4153_[2].w);
                                            let _e8424_ = (_e8423_ & 2139095040u);
                                            if (_e8424_ == 2139095040u) {
                                                phi_16795_ = true;
                                            } else {
                                                phi_16795_ = (_e8424_ == 0u);
                                            }
                                            let _e8428_ = phi_16795_;
                                            let _e14239 = subgroupAdd(bitcast<f32>(select(_e8399_, 0u, _e8404_)));
                                            let _e14243 = subgroupAdd(bitcast<f32>(select(_e8407_, 0u, _e8412_)));
                                            let _e14247 = subgroupAdd(bitcast<f32>(select(_e8415_, 0u, _e8420_)));
                                            let _e14251 = subgroupAdd(bitcast<f32>(select(_e8423_, 0u, _e8428_)));
                                            if _e7150_ {
                                                phi_16810_ = array<f32, 4>(_e14239, _e14243, _e14247, _e14251);
                                            } else {
                                                phi_16810_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8437_ = phi_16810_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e8437_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e8437_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e8437_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e8437_[3];
                                            workgroupBarrier();
                                            phi_16843_ = 128u;
                                            loop {
                                                let _e8443_ = phi_16843_;
                                                let _e8444_ = (_e8443_ > 0u);
                                                if _e8444_ {
                                                    if (_e7113_ < _e8443_) {
                                                        let _e8446_ = (_e7113_ + _e8443_);
                                                        if (_e8446_ < 1024u) {
                                                        } else {
                                                            phi_20663_ = true;
                                                            break;
                                                        }
                                                        let _e8449_ = scan_scratch[_e8446_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20663_ = true;
                                                            break;
                                                        }
                                                        let _e8450_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e8450_ + _e8449_);
                                                        let _e8452_ = (256u + _e8446_);
                                                        if (_e8452_ < 1024u) {
                                                        } else {
                                                            phi_20663_ = true;
                                                            break;
                                                        }
                                                        let _e8455_ = scan_scratch[_e8452_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20663_ = true;
                                                            break;
                                                        }
                                                        let _e8456_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e8456_ + _e8455_);
                                                        let _e8458_ = (512u + _e8446_);
                                                        if (_e8458_ < 1024u) {
                                                        } else {
                                                            phi_20663_ = true;
                                                            break;
                                                        }
                                                        let _e8461_ = scan_scratch[_e8458_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20663_ = true;
                                                            break;
                                                        }
                                                        let _e8462_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e8462_ + _e8461_);
                                                        let _e8464_ = (768u + _e8446_);
                                                        if (_e8464_ < 1024u) {
                                                        } else {
                                                            phi_20663_ = true;
                                                            break;
                                                        }
                                                        let _e8467_ = scan_scratch[_e8464_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20663_ = true;
                                                            break;
                                                        }
                                                        let _e8468_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e8468_ + _e8467_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16844_ = (_e8443_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16844_ = u32();
                                                }
                                                let _e8473_ = phi_16844_;
                                                phi_16843_ = _e8473_;
                                                phi_20663_ = _e8352_;
                                                if !(_e8444_) {
                                                    break;
                                                }
                                            }
                                            let _e8476_ = phi_20663_;
                                            if _e8476_ {
                                                break;
                                            }
                                            let _e8477_ = scan_scratch[0];
                                            let _e8478_ = bitcast<u32>(_e8477_);
                                            let _e8479_ = (_e8478_ & 2139095040u);
                                            if (_e8479_ == 2139095040u) {
                                                phi_16944_ = true;
                                            } else {
                                                phi_16944_ = (_e8479_ == 0u);
                                            }
                                            let _e8483_ = phi_16944_;
                                            let _e8486_ = scan_scratch[256];
                                            let _e8487_ = bitcast<u32>(_e8486_);
                                            let _e8488_ = (_e8487_ & 2139095040u);
                                            if (_e8488_ == 2139095040u) {
                                                phi_16962_ = true;
                                            } else {
                                                phi_16962_ = (_e8488_ == 0u);
                                            }
                                            let _e8492_ = phi_16962_;
                                            let _e8495_ = scan_scratch[512];
                                            let _e8496_ = bitcast<u32>(_e8495_);
                                            let _e8497_ = (_e8496_ & 2139095040u);
                                            if (_e8497_ == 2139095040u) {
                                                phi_16980_ = true;
                                            } else {
                                                phi_16980_ = (_e8497_ == 0u);
                                            }
                                            let _e8501_ = phi_16980_;
                                            let _e8504_ = scan_scratch[768];
                                            let _e8505_ = bitcast<u32>(_e8504_);
                                            let _e8506_ = (_e8505_ & 2139095040u);
                                            if (_e8506_ == 2139095040u) {
                                                phi_16998_ = true;
                                            } else {
                                                phi_16998_ = (_e8506_ == 0u);
                                            }
                                            let _e8510_ = phi_16998_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e8514_ = (_e8394_ < _e107_);
                                                if _e8514_ {
                                                    if _e8514_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8394_] = vec4<f32>(bitcast<f32>(select(_e8478_, 0u, _e8483_)), bitcast<f32>(select(_e8487_, 0u, _e8492_)), bitcast<f32>(select(_e8496_, 0u, _e8501_)), bitcast<f32>(select(_e8505_, 0u, _e8510_)));
                                                }
                                            }
                                            let _e8518_ = (_e7100_ + 11u);
                                            let _e8523_ = bitcast<u32>(_e4153_[3].x);
                                            let _e8524_ = (_e8523_ & 2139095040u);
                                            if (_e8524_ == 2139095040u) {
                                                phi_17036_ = true;
                                            } else {
                                                phi_17036_ = (_e8524_ == 0u);
                                            }
                                            let _e8528_ = phi_17036_;
                                            let _e8531_ = bitcast<u32>(_e4153_[3].y);
                                            let _e8532_ = (_e8531_ & 2139095040u);
                                            if (_e8532_ == 2139095040u) {
                                                phi_17052_ = true;
                                            } else {
                                                phi_17052_ = (_e8532_ == 0u);
                                            }
                                            let _e8536_ = phi_17052_;
                                            let _e8539_ = bitcast<u32>(_e4153_[3].z);
                                            let _e8540_ = (_e8539_ & 2139095040u);
                                            if (_e8540_ == 2139095040u) {
                                                phi_17068_ = true;
                                            } else {
                                                phi_17068_ = (_e8540_ == 0u);
                                            }
                                            let _e8544_ = phi_17068_;
                                            let _e8547_ = bitcast<u32>(_e4153_[3].w);
                                            let _e8548_ = (_e8547_ & 2139095040u);
                                            if (_e8548_ == 2139095040u) {
                                                phi_17084_ = true;
                                            } else {
                                                phi_17084_ = (_e8548_ == 0u);
                                            }
                                            let _e8552_ = phi_17084_;
                                            let _e14456 = subgroupAdd(bitcast<f32>(select(_e8523_, 0u, _e8528_)));
                                            let _e14460 = subgroupAdd(bitcast<f32>(select(_e8531_, 0u, _e8536_)));
                                            let _e14464 = subgroupAdd(bitcast<f32>(select(_e8539_, 0u, _e8544_)));
                                            let _e14468 = subgroupAdd(bitcast<f32>(select(_e8547_, 0u, _e8552_)));
                                            if _e7150_ {
                                                phi_17099_ = array<f32, 4>(_e14456, _e14460, _e14464, _e14468);
                                            } else {
                                                phi_17099_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8561_ = phi_17099_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e8561_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e8561_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e8561_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e8561_[3];
                                            workgroupBarrier();
                                            phi_17132_ = 128u;
                                            loop {
                                                let _e8567_ = phi_17132_;
                                                let _e8568_ = (_e8567_ > 0u);
                                                if _e8568_ {
                                                    if (_e7113_ < _e8567_) {
                                                        let _e8570_ = (_e7113_ + _e8567_);
                                                        if (_e8570_ < 1024u) {
                                                        } else {
                                                            phi_20686_ = true;
                                                            break;
                                                        }
                                                        let _e8573_ = scan_scratch[_e8570_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20686_ = true;
                                                            break;
                                                        }
                                                        let _e8574_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e8574_ + _e8573_);
                                                        let _e8576_ = (256u + _e8570_);
                                                        if (_e8576_ < 1024u) {
                                                        } else {
                                                            phi_20686_ = true;
                                                            break;
                                                        }
                                                        let _e8579_ = scan_scratch[_e8576_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20686_ = true;
                                                            break;
                                                        }
                                                        let _e8580_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e8580_ + _e8579_);
                                                        let _e8582_ = (512u + _e8570_);
                                                        if (_e8582_ < 1024u) {
                                                        } else {
                                                            phi_20686_ = true;
                                                            break;
                                                        }
                                                        let _e8585_ = scan_scratch[_e8582_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20686_ = true;
                                                            break;
                                                        }
                                                        let _e8586_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e8586_ + _e8585_);
                                                        let _e8588_ = (768u + _e8570_);
                                                        if (_e8588_ < 1024u) {
                                                        } else {
                                                            phi_20686_ = true;
                                                            break;
                                                        }
                                                        let _e8591_ = scan_scratch[_e8588_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20686_ = true;
                                                            break;
                                                        }
                                                        let _e8592_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e8592_ + _e8591_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17133_ = (_e8567_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17133_ = u32();
                                                }
                                                let _e8597_ = phi_17133_;
                                                phi_17132_ = _e8597_;
                                                phi_20686_ = _e8476_;
                                                if !(_e8568_) {
                                                    break;
                                                }
                                            }
                                            let _e8600_ = phi_20686_;
                                            if _e8600_ {
                                                break;
                                            }
                                            let _e8601_ = scan_scratch[0];
                                            let _e8602_ = bitcast<u32>(_e8601_);
                                            let _e8603_ = (_e8602_ & 2139095040u);
                                            if (_e8603_ == 2139095040u) {
                                                phi_17233_ = true;
                                            } else {
                                                phi_17233_ = (_e8603_ == 0u);
                                            }
                                            let _e8607_ = phi_17233_;
                                            let _e8610_ = scan_scratch[256];
                                            let _e8611_ = bitcast<u32>(_e8610_);
                                            let _e8612_ = (_e8611_ & 2139095040u);
                                            if (_e8612_ == 2139095040u) {
                                                phi_17251_ = true;
                                            } else {
                                                phi_17251_ = (_e8612_ == 0u);
                                            }
                                            let _e8616_ = phi_17251_;
                                            let _e8619_ = scan_scratch[512];
                                            let _e8620_ = bitcast<u32>(_e8619_);
                                            let _e8621_ = (_e8620_ & 2139095040u);
                                            if (_e8621_ == 2139095040u) {
                                                phi_17269_ = true;
                                            } else {
                                                phi_17269_ = (_e8621_ == 0u);
                                            }
                                            let _e8625_ = phi_17269_;
                                            let _e8628_ = scan_scratch[768];
                                            let _e8629_ = bitcast<u32>(_e8628_);
                                            let _e8630_ = (_e8629_ & 2139095040u);
                                            if (_e8630_ == 2139095040u) {
                                                phi_17287_ = true;
                                            } else {
                                                phi_17287_ = (_e8630_ == 0u);
                                            }
                                            let _e8634_ = phi_17287_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e8638_ = (_e8518_ < _e107_);
                                                if _e8638_ {
                                                    if _e8638_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8518_] = vec4<f32>(bitcast<f32>(select(_e8602_, 0u, _e8607_)), bitcast<f32>(select(_e8611_, 0u, _e8616_)), bitcast<f32>(select(_e8620_, 0u, _e8625_)), bitcast<f32>(select(_e8629_, 0u, _e8634_)));
                                                }
                                            }
                                            let _e8641_ = (_e7100_ + 12u);
                                            let _e8642_ = bitcast<u32>(_e4151_);
                                            let _e8643_ = (_e8642_ & 2139095040u);
                                            if (_e8643_ == 2139095040u) {
                                                phi_17320_ = true;
                                            } else {
                                                phi_17320_ = (_e8643_ == 0u);
                                            }
                                            let _e8647_ = phi_17320_;
                                            let _e14638 = subgroupAdd(bitcast<f32>(select(_e8642_, 0u, _e8647_)));
                                            let _e14640 = subgroupAdd(0f);
                                            let _e14642 = subgroupAdd(0f);
                                            let _e14644 = subgroupAdd(0f);
                                            if _e7150_ {
                                                phi_17383_ = array<f32, 4>(_e14638, _e14640, _e14642, _e14644);
                                            } else {
                                                phi_17383_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8656_ = phi_17383_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e8656_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e8656_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e8656_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e8656_[3];
                                            workgroupBarrier();
                                            phi_17416_ = 128u;
                                            loop {
                                                let _e8662_ = phi_17416_;
                                                let _e8663_ = (_e8662_ > 0u);
                                                if _e8663_ {
                                                    if (_e7113_ < _e8662_) {
                                                        let _e8665_ = (_e7113_ + _e8662_);
                                                        if (_e8665_ < 1024u) {
                                                        } else {
                                                            phi_20709_ = true;
                                                            break;
                                                        }
                                                        let _e8668_ = scan_scratch[_e8665_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20709_ = true;
                                                            break;
                                                        }
                                                        let _e8669_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e8669_ + _e8668_);
                                                        let _e8671_ = (256u + _e8665_);
                                                        if (_e8671_ < 1024u) {
                                                        } else {
                                                            phi_20709_ = true;
                                                            break;
                                                        }
                                                        let _e8674_ = scan_scratch[_e8671_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20709_ = true;
                                                            break;
                                                        }
                                                        let _e8675_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e8675_ + _e8674_);
                                                        let _e8677_ = (512u + _e8665_);
                                                        if (_e8677_ < 1024u) {
                                                        } else {
                                                            phi_20709_ = true;
                                                            break;
                                                        }
                                                        let _e8680_ = scan_scratch[_e8677_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20709_ = true;
                                                            break;
                                                        }
                                                        let _e8681_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e8681_ + _e8680_);
                                                        let _e8683_ = (768u + _e8665_);
                                                        if (_e8683_ < 1024u) {
                                                        } else {
                                                            phi_20709_ = true;
                                                            break;
                                                        }
                                                        let _e8686_ = scan_scratch[_e8683_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20709_ = true;
                                                            break;
                                                        }
                                                        let _e8687_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e8687_ + _e8686_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17417_ = (_e8662_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17417_ = u32();
                                                }
                                                let _e8692_ = phi_17417_;
                                                phi_17416_ = _e8692_;
                                                phi_20709_ = _e8600_;
                                                if !(_e8663_) {
                                                    break;
                                                }
                                            }
                                            let _e8695_ = phi_20709_;
                                            if _e8695_ {
                                                break;
                                            }
                                            let _e8696_ = scan_scratch[0];
                                            let _e8697_ = bitcast<u32>(_e8696_);
                                            let _e8698_ = (_e8697_ & 2139095040u);
                                            if (_e8698_ == 2139095040u) {
                                                phi_17517_ = true;
                                            } else {
                                                phi_17517_ = (_e8698_ == 0u);
                                            }
                                            let _e8702_ = phi_17517_;
                                            let _e8705_ = scan_scratch[256];
                                            let _e8706_ = bitcast<u32>(_e8705_);
                                            let _e8707_ = (_e8706_ & 2139095040u);
                                            if (_e8707_ == 2139095040u) {
                                                phi_17535_ = true;
                                            } else {
                                                phi_17535_ = (_e8707_ == 0u);
                                            }
                                            let _e8711_ = phi_17535_;
                                            let _e8714_ = scan_scratch[512];
                                            let _e8715_ = bitcast<u32>(_e8714_);
                                            let _e8716_ = (_e8715_ & 2139095040u);
                                            if (_e8716_ == 2139095040u) {
                                                phi_17553_ = true;
                                            } else {
                                                phi_17553_ = (_e8716_ == 0u);
                                            }
                                            let _e8720_ = phi_17553_;
                                            let _e8723_ = scan_scratch[768];
                                            let _e8724_ = bitcast<u32>(_e8723_);
                                            let _e8725_ = (_e8724_ & 2139095040u);
                                            if (_e8725_ == 2139095040u) {
                                                phi_17571_ = true;
                                            } else {
                                                phi_17571_ = (_e8725_ == 0u);
                                            }
                                            let _e8729_ = phi_17571_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e8733_ = (_e8641_ < _e107_);
                                                if _e8733_ {
                                                    if _e8733_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8641_] = vec4<f32>(bitcast<f32>(select(_e8697_, 0u, _e8702_)), bitcast<f32>(select(_e8706_, 0u, _e8711_)), bitcast<f32>(select(_e8715_, 0u, _e8720_)), bitcast<f32>(select(_e8724_, 0u, _e8729_)));
                                                }
                                            }
                                            phi_20745_ = _e8695_;
                                        } else {
                                            phi_20745_ = _e7774_;
                                        }
                                        let _e8737_ = phi_20745_;
                                        if (_e288_ == 0u) {
                                            let _e8739_ = (_e7100_ + 13u);
                                            let _e8744_ = bitcast<u32>(_e7097_.x);
                                            let _e8745_ = (_e8744_ & 2139095040u);
                                            if (_e8745_ == 2139095040u) {
                                                phi_17612_ = true;
                                            } else {
                                                phi_17612_ = (_e8745_ == 0u);
                                            }
                                            let _e8749_ = phi_17612_;
                                            let _e8752_ = bitcast<u32>(_e7097_.y);
                                            let _e8753_ = (_e8752_ & 2139095040u);
                                            if (_e8753_ == 2139095040u) {
                                                phi_17628_ = true;
                                            } else {
                                                phi_17628_ = (_e8753_ == 0u);
                                            }
                                            let _e8757_ = phi_17628_;
                                            let _e8760_ = bitcast<u32>(_e7097_.z);
                                            let _e8761_ = (_e8760_ & 2139095040u);
                                            if (_e8761_ == 2139095040u) {
                                                phi_17644_ = true;
                                            } else {
                                                phi_17644_ = (_e8761_ == 0u);
                                            }
                                            let _e8765_ = phi_17644_;
                                            let _e8768_ = bitcast<u32>(_e7097_.w);
                                            let _e8769_ = (_e8768_ & 2139095040u);
                                            if (_e8769_ == 2139095040u) {
                                                phi_17660_ = true;
                                            } else {
                                                phi_17660_ = (_e8769_ == 0u);
                                            }
                                            let _e8773_ = phi_17660_;
                                            let _e14848 = subgroupAdd(bitcast<f32>(select(_e8744_, 0u, _e8749_)));
                                            let _e14852 = subgroupAdd(bitcast<f32>(select(_e8752_, 0u, _e8757_)));
                                            let _e14856 = subgroupAdd(bitcast<f32>(select(_e8760_, 0u, _e8765_)));
                                            let _e14860 = subgroupAdd(bitcast<f32>(select(_e8768_, 0u, _e8773_)));
                                            if _e7150_ {
                                                phi_17675_ = array<f32, 4>(_e14848, _e14852, _e14856, _e14860);
                                            } else {
                                                phi_17675_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8782_ = phi_17675_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e8782_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e8782_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e8782_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e8782_[3];
                                            workgroupBarrier();
                                            phi_17708_ = 128u;
                                            loop {
                                                let _e8788_ = phi_17708_;
                                                let _e8789_ = (_e8788_ > 0u);
                                                if _e8789_ {
                                                    if (_e7113_ < _e8788_) {
                                                        let _e8791_ = (_e7113_ + _e8788_);
                                                        if (_e8791_ < 1024u) {
                                                        } else {
                                                            phi_20732_ = true;
                                                            break;
                                                        }
                                                        let _e8794_ = scan_scratch[_e8791_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20732_ = true;
                                                            break;
                                                        }
                                                        let _e8795_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e8795_ + _e8794_);
                                                        let _e8797_ = (256u + _e8791_);
                                                        if (_e8797_ < 1024u) {
                                                        } else {
                                                            phi_20732_ = true;
                                                            break;
                                                        }
                                                        let _e8800_ = scan_scratch[_e8797_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20732_ = true;
                                                            break;
                                                        }
                                                        let _e8801_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e8801_ + _e8800_);
                                                        let _e8803_ = (512u + _e8791_);
                                                        if (_e8803_ < 1024u) {
                                                        } else {
                                                            phi_20732_ = true;
                                                            break;
                                                        }
                                                        let _e8806_ = scan_scratch[_e8803_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20732_ = true;
                                                            break;
                                                        }
                                                        let _e8807_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e8807_ + _e8806_);
                                                        let _e8809_ = (768u + _e8791_);
                                                        if (_e8809_ < 1024u) {
                                                        } else {
                                                            phi_20732_ = true;
                                                            break;
                                                        }
                                                        let _e8812_ = scan_scratch[_e8809_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20732_ = true;
                                                            break;
                                                        }
                                                        let _e8813_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e8813_ + _e8812_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17709_ = (_e8788_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17709_ = u32();
                                                }
                                                let _e8818_ = phi_17709_;
                                                phi_17708_ = _e8818_;
                                                phi_20732_ = _e8737_;
                                                if !(_e8789_) {
                                                    break;
                                                }
                                            }
                                            let _e8821_ = phi_20732_;
                                            if _e8821_ {
                                                break;
                                            }
                                            let _e8822_ = scan_scratch[0];
                                            let _e8823_ = bitcast<u32>(_e8822_);
                                            let _e8824_ = (_e8823_ & 2139095040u);
                                            if (_e8824_ == 2139095040u) {
                                                phi_17809_ = true;
                                            } else {
                                                phi_17809_ = (_e8824_ == 0u);
                                            }
                                            let _e8828_ = phi_17809_;
                                            let _e8831_ = scan_scratch[256];
                                            let _e8832_ = bitcast<u32>(_e8831_);
                                            let _e8833_ = (_e8832_ & 2139095040u);
                                            if (_e8833_ == 2139095040u) {
                                                phi_17827_ = true;
                                            } else {
                                                phi_17827_ = (_e8833_ == 0u);
                                            }
                                            let _e8837_ = phi_17827_;
                                            let _e8840_ = scan_scratch[512];
                                            let _e8841_ = bitcast<u32>(_e8840_);
                                            let _e8842_ = (_e8841_ & 2139095040u);
                                            if (_e8842_ == 2139095040u) {
                                                phi_17845_ = true;
                                            } else {
                                                phi_17845_ = (_e8842_ == 0u);
                                            }
                                            let _e8846_ = phi_17845_;
                                            let _e8849_ = scan_scratch[768];
                                            let _e8850_ = bitcast<u32>(_e8849_);
                                            let _e8851_ = (_e8850_ & 2139095040u);
                                            if (_e8851_ == 2139095040u) {
                                                phi_17863_ = true;
                                            } else {
                                                phi_17863_ = (_e8851_ == 0u);
                                            }
                                            let _e8855_ = phi_17863_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e8859_ = (_e8739_ < _e107_);
                                                if _e8859_ {
                                                    if _e8859_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8739_] = vec4<f32>(bitcast<f32>(select(_e8823_, 0u, _e8828_)), bitcast<f32>(select(_e8832_, 0u, _e8837_)), bitcast<f32>(select(_e8841_, 0u, _e8846_)), bitcast<f32>(select(_e8850_, 0u, _e8855_)));
                                                }
                                            }
                                            let _e8862_ = (_e7100_ + 14u);
                                            let _e8867_ = bitcast<u32>(_e7095_.x);
                                            let _e8868_ = (_e8867_ & 2139095040u);
                                            if (_e8868_ == 2139095040u) {
                                                phi_17900_ = true;
                                            } else {
                                                phi_17900_ = (_e8868_ == 0u);
                                            }
                                            let _e8872_ = phi_17900_;
                                            let _e8875_ = bitcast<u32>(_e7095_.y);
                                            let _e8876_ = (_e8875_ & 2139095040u);
                                            if (_e8876_ == 2139095040u) {
                                                phi_17916_ = true;
                                            } else {
                                                phi_17916_ = (_e8876_ == 0u);
                                            }
                                            let _e8880_ = phi_17916_;
                                            let _e8883_ = bitcast<u32>(_e7095_.z);
                                            let _e8884_ = (_e8883_ & 2139095040u);
                                            if (_e8884_ == 2139095040u) {
                                                phi_17932_ = true;
                                            } else {
                                                phi_17932_ = (_e8884_ == 0u);
                                            }
                                            let _e8888_ = phi_17932_;
                                            let _e8891_ = bitcast<u32>(_e7095_.w);
                                            let _e8892_ = (_e8891_ & 2139095040u);
                                            if (_e8892_ == 2139095040u) {
                                                phi_17948_ = true;
                                            } else {
                                                phi_17948_ = (_e8892_ == 0u);
                                            }
                                            let _e8896_ = phi_17948_;
                                            let _e15061 = subgroupAdd(bitcast<f32>(select(_e8867_, 0u, _e8872_)));
                                            let _e15065 = subgroupAdd(bitcast<f32>(select(_e8875_, 0u, _e8880_)));
                                            let _e15069 = subgroupAdd(bitcast<f32>(select(_e8883_, 0u, _e8888_)));
                                            let _e15073 = subgroupAdd(bitcast<f32>(select(_e8891_, 0u, _e8896_)));
                                            if _e7150_ {
                                                phi_17963_ = array<f32, 4>(_e15061, _e15065, _e15069, _e15073);
                                            } else {
                                                phi_17963_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8905_ = phi_17963_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e8905_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e8905_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e8905_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e8905_[3];
                                            workgroupBarrier();
                                            phi_17996_ = 128u;
                                            loop {
                                                let _e8911_ = phi_17996_;
                                                let _e8912_ = (_e8911_ > 0u);
                                                if _e8912_ {
                                                    if (_e7113_ < _e8911_) {
                                                        let _e8914_ = (_e7113_ + _e8911_);
                                                        if (_e8914_ < 1024u) {
                                                        } else {
                                                            phi_20756_ = true;
                                                            break;
                                                        }
                                                        let _e8917_ = scan_scratch[_e8914_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20756_ = true;
                                                            break;
                                                        }
                                                        let _e8918_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e8918_ + _e8917_);
                                                        let _e8920_ = (256u + _e8914_);
                                                        if (_e8920_ < 1024u) {
                                                        } else {
                                                            phi_20756_ = true;
                                                            break;
                                                        }
                                                        let _e8923_ = scan_scratch[_e8920_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20756_ = true;
                                                            break;
                                                        }
                                                        let _e8924_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e8924_ + _e8923_);
                                                        let _e8926_ = (512u + _e8914_);
                                                        if (_e8926_ < 1024u) {
                                                        } else {
                                                            phi_20756_ = true;
                                                            break;
                                                        }
                                                        let _e8929_ = scan_scratch[_e8926_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20756_ = true;
                                                            break;
                                                        }
                                                        let _e8930_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e8930_ + _e8929_);
                                                        let _e8932_ = (768u + _e8914_);
                                                        if (_e8932_ < 1024u) {
                                                        } else {
                                                            phi_20756_ = true;
                                                            break;
                                                        }
                                                        let _e8935_ = scan_scratch[_e8932_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20756_ = true;
                                                            break;
                                                        }
                                                        let _e8936_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e8936_ + _e8935_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17997_ = (_e8911_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17997_ = u32();
                                                }
                                                let _e8941_ = phi_17997_;
                                                phi_17996_ = _e8941_;
                                                phi_20756_ = _e8821_;
                                                if !(_e8912_) {
                                                    break;
                                                }
                                            }
                                            let _e8944_ = phi_20756_;
                                            if _e8944_ {
                                                break;
                                            }
                                            let _e8945_ = scan_scratch[0];
                                            let _e8946_ = bitcast<u32>(_e8945_);
                                            let _e8947_ = (_e8946_ & 2139095040u);
                                            if (_e8947_ == 2139095040u) {
                                                phi_18097_ = true;
                                            } else {
                                                phi_18097_ = (_e8947_ == 0u);
                                            }
                                            let _e8951_ = phi_18097_;
                                            let _e8954_ = scan_scratch[256];
                                            let _e8955_ = bitcast<u32>(_e8954_);
                                            let _e8956_ = (_e8955_ & 2139095040u);
                                            if (_e8956_ == 2139095040u) {
                                                phi_18115_ = true;
                                            } else {
                                                phi_18115_ = (_e8956_ == 0u);
                                            }
                                            let _e8960_ = phi_18115_;
                                            let _e8963_ = scan_scratch[512];
                                            let _e8964_ = bitcast<u32>(_e8963_);
                                            let _e8965_ = (_e8964_ & 2139095040u);
                                            if (_e8965_ == 2139095040u) {
                                                phi_18133_ = true;
                                            } else {
                                                phi_18133_ = (_e8965_ == 0u);
                                            }
                                            let _e8969_ = phi_18133_;
                                            let _e8972_ = scan_scratch[768];
                                            let _e8973_ = bitcast<u32>(_e8972_);
                                            let _e8974_ = (_e8973_ & 2139095040u);
                                            if (_e8974_ == 2139095040u) {
                                                phi_18151_ = true;
                                            } else {
                                                phi_18151_ = (_e8974_ == 0u);
                                            }
                                            let _e8978_ = phi_18151_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e8982_ = (_e8862_ < _e107_);
                                                if _e8982_ {
                                                    if _e8982_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8862_] = vec4<f32>(bitcast<f32>(select(_e8946_, 0u, _e8951_)), bitcast<f32>(select(_e8955_, 0u, _e8960_)), bitcast<f32>(select(_e8964_, 0u, _e8969_)), bitcast<f32>(select(_e8973_, 0u, _e8978_)));
                                                }
                                            }
                                            let _e8985_ = (_e7100_ + 15u);
                                            let _e8990_ = bitcast<u32>(_e7093_.x);
                                            let _e8991_ = (_e8990_ & 2139095040u);
                                            if (_e8991_ == 2139095040u) {
                                                phi_18188_ = true;
                                            } else {
                                                phi_18188_ = (_e8991_ == 0u);
                                            }
                                            let _e8995_ = phi_18188_;
                                            let _e8998_ = bitcast<u32>(_e7093_.y);
                                            let _e8999_ = (_e8998_ & 2139095040u);
                                            if (_e8999_ == 2139095040u) {
                                                phi_18204_ = true;
                                            } else {
                                                phi_18204_ = (_e8999_ == 0u);
                                            }
                                            let _e9003_ = phi_18204_;
                                            let _e9006_ = bitcast<u32>(_e7093_.z);
                                            let _e9007_ = (_e9006_ & 2139095040u);
                                            if (_e9007_ == 2139095040u) {
                                                phi_18220_ = true;
                                            } else {
                                                phi_18220_ = (_e9007_ == 0u);
                                            }
                                            let _e9011_ = phi_18220_;
                                            let _e9014_ = bitcast<u32>(_e7093_.w);
                                            let _e9015_ = (_e9014_ & 2139095040u);
                                            if (_e9015_ == 2139095040u) {
                                                phi_18236_ = true;
                                            } else {
                                                phi_18236_ = (_e9015_ == 0u);
                                            }
                                            let _e9019_ = phi_18236_;
                                            let _e15274 = subgroupAdd(bitcast<f32>(select(_e8990_, 0u, _e8995_)));
                                            let _e15278 = subgroupAdd(bitcast<f32>(select(_e8998_, 0u, _e9003_)));
                                            let _e15282 = subgroupAdd(bitcast<f32>(select(_e9006_, 0u, _e9011_)));
                                            let _e15286 = subgroupAdd(bitcast<f32>(select(_e9014_, 0u, _e9019_)));
                                            if _e7150_ {
                                                phi_18251_ = array<f32, 4>(_e15274, _e15278, _e15282, _e15286);
                                            } else {
                                                phi_18251_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e9028_ = phi_18251_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e9028_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e9028_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e9028_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e9028_[3];
                                            workgroupBarrier();
                                            phi_18284_ = 128u;
                                            loop {
                                                let _e9034_ = phi_18284_;
                                                let _e9035_ = (_e9034_ > 0u);
                                                if _e9035_ {
                                                    if (_e7113_ < _e9034_) {
                                                        let _e9037_ = (_e7113_ + _e9034_);
                                                        if (_e9037_ < 1024u) {
                                                        } else {
                                                            phi_20779_ = true;
                                                            break;
                                                        }
                                                        let _e9040_ = scan_scratch[_e9037_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20779_ = true;
                                                            break;
                                                        }
                                                        let _e9041_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e9041_ + _e9040_);
                                                        let _e9043_ = (256u + _e9037_);
                                                        if (_e9043_ < 1024u) {
                                                        } else {
                                                            phi_20779_ = true;
                                                            break;
                                                        }
                                                        let _e9046_ = scan_scratch[_e9043_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20779_ = true;
                                                            break;
                                                        }
                                                        let _e9047_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e9047_ + _e9046_);
                                                        let _e9049_ = (512u + _e9037_);
                                                        if (_e9049_ < 1024u) {
                                                        } else {
                                                            phi_20779_ = true;
                                                            break;
                                                        }
                                                        let _e9052_ = scan_scratch[_e9049_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20779_ = true;
                                                            break;
                                                        }
                                                        let _e9053_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e9053_ + _e9052_);
                                                        let _e9055_ = (768u + _e9037_);
                                                        if (_e9055_ < 1024u) {
                                                        } else {
                                                            phi_20779_ = true;
                                                            break;
                                                        }
                                                        let _e9058_ = scan_scratch[_e9055_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20779_ = true;
                                                            break;
                                                        }
                                                        let _e9059_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e9059_ + _e9058_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18285_ = (_e9034_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18285_ = u32();
                                                }
                                                let _e9064_ = phi_18285_;
                                                phi_18284_ = _e9064_;
                                                phi_20779_ = _e8944_;
                                                if !(_e9035_) {
                                                    break;
                                                }
                                            }
                                            let _e9067_ = phi_20779_;
                                            if _e9067_ {
                                                break;
                                            }
                                            let _e9068_ = scan_scratch[0];
                                            let _e9069_ = bitcast<u32>(_e9068_);
                                            let _e9070_ = (_e9069_ & 2139095040u);
                                            if (_e9070_ == 2139095040u) {
                                                phi_18385_ = true;
                                            } else {
                                                phi_18385_ = (_e9070_ == 0u);
                                            }
                                            let _e9074_ = phi_18385_;
                                            let _e9077_ = scan_scratch[256];
                                            let _e9078_ = bitcast<u32>(_e9077_);
                                            let _e9079_ = (_e9078_ & 2139095040u);
                                            if (_e9079_ == 2139095040u) {
                                                phi_18403_ = true;
                                            } else {
                                                phi_18403_ = (_e9079_ == 0u);
                                            }
                                            let _e9083_ = phi_18403_;
                                            let _e9086_ = scan_scratch[512];
                                            let _e9087_ = bitcast<u32>(_e9086_);
                                            let _e9088_ = (_e9087_ & 2139095040u);
                                            if (_e9088_ == 2139095040u) {
                                                phi_18421_ = true;
                                            } else {
                                                phi_18421_ = (_e9088_ == 0u);
                                            }
                                            let _e9092_ = phi_18421_;
                                            let _e9095_ = scan_scratch[768];
                                            let _e9096_ = bitcast<u32>(_e9095_);
                                            let _e9097_ = (_e9096_ & 2139095040u);
                                            if (_e9097_ == 2139095040u) {
                                                phi_18439_ = true;
                                            } else {
                                                phi_18439_ = (_e9097_ == 0u);
                                            }
                                            let _e9101_ = phi_18439_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e9105_ = (_e8985_ < _e107_);
                                                if _e9105_ {
                                                    if _e9105_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8985_] = vec4<f32>(bitcast<f32>(select(_e9069_, 0u, _e9074_)), bitcast<f32>(select(_e9078_, 0u, _e9083_)), bitcast<f32>(select(_e9087_, 0u, _e9092_)), bitcast<f32>(select(_e9096_, 0u, _e9101_)));
                                                }
                                            }
                                            let _e9108_ = (_e7100_ + 16u);
                                            let _e9113_ = bitcast<u32>(_e7091_.x);
                                            let _e9114_ = (_e9113_ & 2139095040u);
                                            if (_e9114_ == 2139095040u) {
                                                phi_18476_ = true;
                                            } else {
                                                phi_18476_ = (_e9114_ == 0u);
                                            }
                                            let _e9118_ = phi_18476_;
                                            let _e9121_ = bitcast<u32>(_e7091_.y);
                                            let _e9122_ = (_e9121_ & 2139095040u);
                                            if (_e9122_ == 2139095040u) {
                                                phi_18492_ = true;
                                            } else {
                                                phi_18492_ = (_e9122_ == 0u);
                                            }
                                            let _e9126_ = phi_18492_;
                                            let _e9129_ = bitcast<u32>(_e7091_.z);
                                            let _e9130_ = (_e9129_ & 2139095040u);
                                            if (_e9130_ == 2139095040u) {
                                                phi_18508_ = true;
                                            } else {
                                                phi_18508_ = (_e9130_ == 0u);
                                            }
                                            let _e9134_ = phi_18508_;
                                            let _e9137_ = bitcast<u32>(_e7091_.w);
                                            let _e9138_ = (_e9137_ & 2139095040u);
                                            if (_e9138_ == 2139095040u) {
                                                phi_18524_ = true;
                                            } else {
                                                phi_18524_ = (_e9138_ == 0u);
                                            }
                                            let _e9142_ = phi_18524_;
                                            let _e15487 = subgroupAdd(bitcast<f32>(select(_e9113_, 0u, _e9118_)));
                                            let _e15491 = subgroupAdd(bitcast<f32>(select(_e9121_, 0u, _e9126_)));
                                            let _e15495 = subgroupAdd(bitcast<f32>(select(_e9129_, 0u, _e9134_)));
                                            let _e15499 = subgroupAdd(bitcast<f32>(select(_e9137_, 0u, _e9142_)));
                                            if _e7150_ {
                                                phi_18539_ = array<f32, 4>(_e15487, _e15491, _e15495, _e15499);
                                            } else {
                                                phi_18539_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e9151_ = phi_18539_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e9151_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e9151_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e9151_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e9151_[3];
                                            workgroupBarrier();
                                            phi_18572_ = 128u;
                                            loop {
                                                let _e9157_ = phi_18572_;
                                                let _e9158_ = (_e9157_ > 0u);
                                                if _e9158_ {
                                                    if (_e7113_ < _e9157_) {
                                                        let _e9160_ = (_e7113_ + _e9157_);
                                                        if (_e9160_ < 1024u) {
                                                        } else {
                                                            phi_20802_ = true;
                                                            break;
                                                        }
                                                        let _e9163_ = scan_scratch[_e9160_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20802_ = true;
                                                            break;
                                                        }
                                                        let _e9164_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e9164_ + _e9163_);
                                                        let _e9166_ = (256u + _e9160_);
                                                        if (_e9166_ < 1024u) {
                                                        } else {
                                                            phi_20802_ = true;
                                                            break;
                                                        }
                                                        let _e9169_ = scan_scratch[_e9166_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20802_ = true;
                                                            break;
                                                        }
                                                        let _e9170_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e9170_ + _e9169_);
                                                        let _e9172_ = (512u + _e9160_);
                                                        if (_e9172_ < 1024u) {
                                                        } else {
                                                            phi_20802_ = true;
                                                            break;
                                                        }
                                                        let _e9175_ = scan_scratch[_e9172_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20802_ = true;
                                                            break;
                                                        }
                                                        let _e9176_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e9176_ + _e9175_);
                                                        let _e9178_ = (768u + _e9160_);
                                                        if (_e9178_ < 1024u) {
                                                        } else {
                                                            phi_20802_ = true;
                                                            break;
                                                        }
                                                        let _e9181_ = scan_scratch[_e9178_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20802_ = true;
                                                            break;
                                                        }
                                                        let _e9182_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e9182_ + _e9181_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18573_ = (_e9157_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18573_ = u32();
                                                }
                                                let _e9187_ = phi_18573_;
                                                phi_18572_ = _e9187_;
                                                phi_20802_ = _e9067_;
                                                if !(_e9158_) {
                                                    break;
                                                }
                                            }
                                            let _e9190_ = phi_20802_;
                                            if _e9190_ {
                                                break;
                                            }
                                            let _e9191_ = scan_scratch[0];
                                            let _e9192_ = bitcast<u32>(_e9191_);
                                            let _e9193_ = (_e9192_ & 2139095040u);
                                            if (_e9193_ == 2139095040u) {
                                                phi_18673_ = true;
                                            } else {
                                                phi_18673_ = (_e9193_ == 0u);
                                            }
                                            let _e9197_ = phi_18673_;
                                            let _e9200_ = scan_scratch[256];
                                            let _e9201_ = bitcast<u32>(_e9200_);
                                            let _e9202_ = (_e9201_ & 2139095040u);
                                            if (_e9202_ == 2139095040u) {
                                                phi_18691_ = true;
                                            } else {
                                                phi_18691_ = (_e9202_ == 0u);
                                            }
                                            let _e9206_ = phi_18691_;
                                            let _e9209_ = scan_scratch[512];
                                            let _e9210_ = bitcast<u32>(_e9209_);
                                            let _e9211_ = (_e9210_ & 2139095040u);
                                            if (_e9211_ == 2139095040u) {
                                                phi_18709_ = true;
                                            } else {
                                                phi_18709_ = (_e9211_ == 0u);
                                            }
                                            let _e9215_ = phi_18709_;
                                            let _e9218_ = scan_scratch[768];
                                            let _e9219_ = bitcast<u32>(_e9218_);
                                            let _e9220_ = (_e9219_ & 2139095040u);
                                            if (_e9220_ == 2139095040u) {
                                                phi_18727_ = true;
                                            } else {
                                                phi_18727_ = (_e9220_ == 0u);
                                            }
                                            let _e9224_ = phi_18727_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e9228_ = (_e9108_ < _e107_);
                                                if _e9228_ {
                                                    if _e9228_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e9108_] = vec4<f32>(bitcast<f32>(select(_e9192_, 0u, _e9197_)), bitcast<f32>(select(_e9201_, 0u, _e9206_)), bitcast<f32>(select(_e9210_, 0u, _e9215_)), bitcast<f32>(select(_e9219_, 0u, _e9224_)));
                                                }
                                            }
                                            let _e9231_ = (_e7100_ + 17u);
                                            let _e9236_ = bitcast<u32>(_e7089_.x);
                                            let _e9237_ = (_e9236_ & 2139095040u);
                                            if (_e9237_ == 2139095040u) {
                                                phi_18764_ = true;
                                            } else {
                                                phi_18764_ = (_e9237_ == 0u);
                                            }
                                            let _e9241_ = phi_18764_;
                                            let _e9244_ = bitcast<u32>(_e7089_.y);
                                            let _e9245_ = (_e9244_ & 2139095040u);
                                            if (_e9245_ == 2139095040u) {
                                                phi_18780_ = true;
                                            } else {
                                                phi_18780_ = (_e9245_ == 0u);
                                            }
                                            let _e9249_ = phi_18780_;
                                            let _e9252_ = bitcast<u32>(_e7089_.z);
                                            let _e9253_ = (_e9252_ & 2139095040u);
                                            if (_e9253_ == 2139095040u) {
                                                phi_18796_ = true;
                                            } else {
                                                phi_18796_ = (_e9253_ == 0u);
                                            }
                                            let _e9257_ = phi_18796_;
                                            let _e9260_ = bitcast<u32>(_e7089_.w);
                                            let _e9261_ = (_e9260_ & 2139095040u);
                                            if (_e9261_ == 2139095040u) {
                                                phi_18812_ = true;
                                            } else {
                                                phi_18812_ = (_e9261_ == 0u);
                                            }
                                            let _e9265_ = phi_18812_;
                                            let _e15700 = subgroupAdd(bitcast<f32>(select(_e9236_, 0u, _e9241_)));
                                            let _e15704 = subgroupAdd(bitcast<f32>(select(_e9244_, 0u, _e9249_)));
                                            let _e15708 = subgroupAdd(bitcast<f32>(select(_e9252_, 0u, _e9257_)));
                                            let _e15712 = subgroupAdd(bitcast<f32>(select(_e9260_, 0u, _e9265_)));
                                            if _e7150_ {
                                                phi_18827_ = array<f32, 4>(_e15700, _e15704, _e15708, _e15712);
                                            } else {
                                                phi_18827_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e9274_ = phi_18827_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e9274_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e9274_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e9274_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e9274_[3];
                                            workgroupBarrier();
                                            phi_18860_ = 128u;
                                            loop {
                                                let _e9280_ = phi_18860_;
                                                let _e9281_ = (_e9280_ > 0u);
                                                if _e9281_ {
                                                    if (_e7113_ < _e9280_) {
                                                        let _e9283_ = (_e7113_ + _e9280_);
                                                        if (_e9283_ < 1024u) {
                                                        } else {
                                                            phi_20825_ = true;
                                                            break;
                                                        }
                                                        let _e9286_ = scan_scratch[_e9283_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20825_ = true;
                                                            break;
                                                        }
                                                        let _e9287_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e9287_ + _e9286_);
                                                        let _e9289_ = (256u + _e9283_);
                                                        if (_e9289_ < 1024u) {
                                                        } else {
                                                            phi_20825_ = true;
                                                            break;
                                                        }
                                                        let _e9292_ = scan_scratch[_e9289_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20825_ = true;
                                                            break;
                                                        }
                                                        let _e9293_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e9293_ + _e9292_);
                                                        let _e9295_ = (512u + _e9283_);
                                                        if (_e9295_ < 1024u) {
                                                        } else {
                                                            phi_20825_ = true;
                                                            break;
                                                        }
                                                        let _e9298_ = scan_scratch[_e9295_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20825_ = true;
                                                            break;
                                                        }
                                                        let _e9299_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e9299_ + _e9298_);
                                                        let _e9301_ = (768u + _e9283_);
                                                        if (_e9301_ < 1024u) {
                                                        } else {
                                                            phi_20825_ = true;
                                                            break;
                                                        }
                                                        let _e9304_ = scan_scratch[_e9301_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20825_ = true;
                                                            break;
                                                        }
                                                        let _e9305_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e9305_ + _e9304_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18861_ = (_e9280_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18861_ = u32();
                                                }
                                                let _e9310_ = phi_18861_;
                                                phi_18860_ = _e9310_;
                                                phi_20825_ = _e9190_;
                                                if !(_e9281_) {
                                                    break;
                                                }
                                            }
                                            let _e9313_ = phi_20825_;
                                            if _e9313_ {
                                                break;
                                            }
                                            let _e9314_ = scan_scratch[0];
                                            let _e9315_ = bitcast<u32>(_e9314_);
                                            let _e9316_ = (_e9315_ & 2139095040u);
                                            if (_e9316_ == 2139095040u) {
                                                phi_18961_ = true;
                                            } else {
                                                phi_18961_ = (_e9316_ == 0u);
                                            }
                                            let _e9320_ = phi_18961_;
                                            let _e9323_ = scan_scratch[256];
                                            let _e9324_ = bitcast<u32>(_e9323_);
                                            let _e9325_ = (_e9324_ & 2139095040u);
                                            if (_e9325_ == 2139095040u) {
                                                phi_18979_ = true;
                                            } else {
                                                phi_18979_ = (_e9325_ == 0u);
                                            }
                                            let _e9329_ = phi_18979_;
                                            let _e9332_ = scan_scratch[512];
                                            let _e9333_ = bitcast<u32>(_e9332_);
                                            let _e9334_ = (_e9333_ & 2139095040u);
                                            if (_e9334_ == 2139095040u) {
                                                phi_18997_ = true;
                                            } else {
                                                phi_18997_ = (_e9334_ == 0u);
                                            }
                                            let _e9338_ = phi_18997_;
                                            let _e9341_ = scan_scratch[768];
                                            let _e9342_ = bitcast<u32>(_e9341_);
                                            let _e9343_ = (_e9342_ & 2139095040u);
                                            if (_e9343_ == 2139095040u) {
                                                phi_19015_ = true;
                                            } else {
                                                phi_19015_ = (_e9343_ == 0u);
                                            }
                                            let _e9347_ = phi_19015_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e9351_ = (_e9231_ < _e107_);
                                                if _e9351_ {
                                                    if _e9351_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e9231_] = vec4<f32>(bitcast<f32>(select(_e9315_, 0u, _e9320_)), bitcast<f32>(select(_e9324_, 0u, _e9329_)), bitcast<f32>(select(_e9333_, 0u, _e9338_)), bitcast<f32>(select(_e9342_, 0u, _e9347_)));
                                                }
                                            }
                                            let _e9354_ = (_e7100_ + 18u);
                                            let _e9359_ = bitcast<u32>(_e7087_.x);
                                            let _e9360_ = (_e9359_ & 2139095040u);
                                            if (_e9360_ == 2139095040u) {
                                                phi_19052_ = true;
                                            } else {
                                                phi_19052_ = (_e9360_ == 0u);
                                            }
                                            let _e9364_ = phi_19052_;
                                            let _e9367_ = bitcast<u32>(_e7087_.y);
                                            let _e9368_ = (_e9367_ & 2139095040u);
                                            if (_e9368_ == 2139095040u) {
                                                phi_19068_ = true;
                                            } else {
                                                phi_19068_ = (_e9368_ == 0u);
                                            }
                                            let _e9372_ = phi_19068_;
                                            let _e9375_ = bitcast<u32>(_e7087_.z);
                                            let _e9376_ = (_e9375_ & 2139095040u);
                                            if (_e9376_ == 2139095040u) {
                                                phi_19084_ = true;
                                            } else {
                                                phi_19084_ = (_e9376_ == 0u);
                                            }
                                            let _e9380_ = phi_19084_;
                                            let _e9383_ = bitcast<u32>(_e7087_.w);
                                            let _e9384_ = (_e9383_ & 2139095040u);
                                            if (_e9384_ == 2139095040u) {
                                                phi_19100_ = true;
                                            } else {
                                                phi_19100_ = (_e9384_ == 0u);
                                            }
                                            let _e9388_ = phi_19100_;
                                            let _e15913 = subgroupAdd(bitcast<f32>(select(_e9359_, 0u, _e9364_)));
                                            let _e15917 = subgroupAdd(bitcast<f32>(select(_e9367_, 0u, _e9372_)));
                                            let _e15921 = subgroupAdd(bitcast<f32>(select(_e9375_, 0u, _e9380_)));
                                            let _e15925 = subgroupAdd(bitcast<f32>(select(_e9383_, 0u, _e9388_)));
                                            if _e7150_ {
                                                phi_19115_ = array<f32, 4>(_e15913, _e15917, _e15921, _e15925);
                                            } else {
                                                phi_19115_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e9397_ = phi_19115_;
                                            if _e7155_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7113_] = _e9397_[0];
                                            if _e7159_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7158_] = _e9397_[1];
                                            if _e7163_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7162_] = _e9397_[2];
                                            if _e7167_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7166_] = _e9397_[3];
                                            workgroupBarrier();
                                            phi_19148_ = 128u;
                                            loop {
                                                let _e9403_ = phi_19148_;
                                                let _e9404_ = (_e9403_ > 0u);
                                                if _e9404_ {
                                                    if (_e7113_ < _e9403_) {
                                                        let _e9406_ = (_e7113_ + _e9403_);
                                                        if (_e9406_ < 1024u) {
                                                        } else {
                                                            phi_20848_ = true;
                                                            break;
                                                        }
                                                        let _e9409_ = scan_scratch[_e9406_];
                                                        if _e7155_ {
                                                        } else {
                                                            phi_20848_ = true;
                                                            break;
                                                        }
                                                        let _e9410_ = scan_scratch[_e7113_];
                                                        scan_scratch[_e7113_] = (_e9410_ + _e9409_);
                                                        let _e9412_ = (256u + _e9406_);
                                                        if (_e9412_ < 1024u) {
                                                        } else {
                                                            phi_20848_ = true;
                                                            break;
                                                        }
                                                        let _e9415_ = scan_scratch[_e9412_];
                                                        if _e7159_ {
                                                        } else {
                                                            phi_20848_ = true;
                                                            break;
                                                        }
                                                        let _e9416_ = scan_scratch[_e7158_];
                                                        scan_scratch[_e7158_] = (_e9416_ + _e9415_);
                                                        let _e9418_ = (512u + _e9406_);
                                                        if (_e9418_ < 1024u) {
                                                        } else {
                                                            phi_20848_ = true;
                                                            break;
                                                        }
                                                        let _e9421_ = scan_scratch[_e9418_];
                                                        if _e7163_ {
                                                        } else {
                                                            phi_20848_ = true;
                                                            break;
                                                        }
                                                        let _e9422_ = scan_scratch[_e7162_];
                                                        scan_scratch[_e7162_] = (_e9422_ + _e9421_);
                                                        let _e9424_ = (768u + _e9406_);
                                                        if (_e9424_ < 1024u) {
                                                        } else {
                                                            phi_20848_ = true;
                                                            break;
                                                        }
                                                        let _e9427_ = scan_scratch[_e9424_];
                                                        if _e7167_ {
                                                        } else {
                                                            phi_20848_ = true;
                                                            break;
                                                        }
                                                        let _e9428_ = scan_scratch[_e7166_];
                                                        scan_scratch[_e7166_] = (_e9428_ + _e9427_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_19149_ = (_e9403_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_19149_ = u32();
                                                }
                                                let _e9433_ = phi_19149_;
                                                phi_19148_ = _e9433_;
                                                phi_20848_ = _e9313_;
                                                if !(_e9404_) {
                                                    break;
                                                }
                                            }
                                            let _e9436_ = phi_20848_;
                                            if _e9436_ {
                                                break;
                                            }
                                            let _e9437_ = scan_scratch[0];
                                            let _e9438_ = bitcast<u32>(_e9437_);
                                            let _e9439_ = (_e9438_ & 2139095040u);
                                            if (_e9439_ == 2139095040u) {
                                                phi_19249_ = true;
                                            } else {
                                                phi_19249_ = (_e9439_ == 0u);
                                            }
                                            let _e9443_ = phi_19249_;
                                            let _e9446_ = scan_scratch[256];
                                            let _e9447_ = bitcast<u32>(_e9446_);
                                            let _e9448_ = (_e9447_ & 2139095040u);
                                            if (_e9448_ == 2139095040u) {
                                                phi_19267_ = true;
                                            } else {
                                                phi_19267_ = (_e9448_ == 0u);
                                            }
                                            let _e9452_ = phi_19267_;
                                            let _e9455_ = scan_scratch[512];
                                            let _e9456_ = bitcast<u32>(_e9455_);
                                            let _e9457_ = (_e9456_ & 2139095040u);
                                            if (_e9457_ == 2139095040u) {
                                                phi_19285_ = true;
                                            } else {
                                                phi_19285_ = (_e9457_ == 0u);
                                            }
                                            let _e9461_ = phi_19285_;
                                            let _e9464_ = scan_scratch[768];
                                            let _e9465_ = bitcast<u32>(_e9464_);
                                            let _e9466_ = (_e9465_ & 2139095040u);
                                            if (_e9466_ == 2139095040u) {
                                                phi_19303_ = true;
                                            } else {
                                                phi_19303_ = (_e9466_ == 0u);
                                            }
                                            let _e9470_ = phi_19303_;
                                            workgroupBarrier();
                                            if _e7244_ {
                                                let _e9474_ = (_e9354_ < _e107_);
                                                if _e9474_ {
                                                    if _e9474_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e9354_] = vec4<f32>(bitcast<f32>(select(_e9438_, 0u, _e9443_)), bitcast<f32>(select(_e9447_, 0u, _e9452_)), bitcast<f32>(select(_e9456_, 0u, _e9461_)), bitcast<f32>(select(_e9465_, 0u, _e9470_)));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            break;
        }
    }
    return;
}

@compute @workgroup_size(256, 1, 1) 
fn strip_lm_adj_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(subgroup_invocation_id) sg_lid: u32) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    sg_lid_1_ = sg_lid;
    function_();
    return;
}

struct type_6_ {
    member: array<vec4<f32>>,
}

struct type_13_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: u32,
    member_5_: u32,
    member_6_: u32,
    member_7_: u32,
}

struct type_14_ {
    member: type_13_,
}

struct type_21_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
    member_6_: f32,
    member_7_: f32,
}

struct type_24_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
}

struct type_28_ {
    member: vec4<f32>,
    member_1_: vec4<f32>,
}

struct type_30_ {
    member: array<vec4<f32>, 4>,
    member_1_: vec4<f32>,
    member_2_: vec4<f32>,
    member_3_: f32,
}

struct type_31_ {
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
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_14_;
@group(0) @binding(1) 
var<storage> inputs: type_6_;
@group(0) @binding(4) 
var<storage> tile_checkpoints: type_6_;
@group(0) @binding(5) 
var<storage> upstream_adjs: type_6_;
@group(0) @binding(6) 
var<storage, read_write> downstream_adjs: type_6_;
@group(0) @binding(7) 
var<storage, read_write> param_grads: type_6_;
@group(0) @binding(8) 
var<storage, read_write> tile_adj_boundaries: type_6_;
@group(0) @binding(2) 
var<storage> mod_inputs: type_6_;
@group(0) @binding(3) 
var<storage> stage_params: type_6_;
var<workgroup> scan_scratch: array<f32, 1024>;

fn function_() {
    var local: array<type_24_, 4>;
    var local_1_: array<array<f32, 2>, 4>;
    var phi_1599_: vec4<f32>;
    var phi_1612_: vec4<f32>;
    var phi_1625_: vec4<f32>;
    var phi_1638_: vec4<f32>;
    var phi_1651_: vec4<f32>;
    var phi_1664_: vec4<f32>;
    var phi_1677_: vec4<f32>;
    var phi_1690_: vec4<f32>;
    var phi_1703_: vec4<f32>;
    var phi_1716_: vec4<f32>;
    var phi_1729_: vec4<f32>;
    var phi_1742_: vec4<f32>;
    var phi_1755_: vec4<f32>;
    var phi_1769_: vec4<f32>;
    var phi_1782_: vec4<f32>;
    var phi_1795_: vec4<f32>;
    var phi_1808_: vec4<f32>;
    var phi_1821_: vec4<f32>;
    var phi_1834_: vec4<f32>;
    var phi_1884_: u32;
    var phi_2411_: vec4<f32>;
    var phi_2423_: bool;
    var phi_2440_: bool;
    var phi_2457_: bool;
    var phi_2474_: bool;
    var phi_2496_: vec4<f32>;
    var phi_2508_: bool;
    var phi_2525_: bool;
    var phi_2542_: bool;
    var phi_2559_: bool;
    var phi_2566_: vec4<f32>;
    var phi_1909_: vec4<f32>;
    var phi_1925_: vec4<f32>;
    var phi_1926_: vec4<f32>;
    var phi_2090_: bool;
    var phi_2107_: bool;
    var phi_2124_: bool;
    var phi_2141_: bool;
    var phi_2158_: bool;
    var phi_2175_: bool;
    var phi_2271_: bool;
    var phi_2287_: bool;
    var phi_2303_: bool;
    var phi_2319_: bool;
    var phi_2340_: bool;
    var phi_2356_: bool;
    var phi_2372_: bool;
    var phi_2388_: bool;
    var phi_1941_: bool;
    var phi_1958_: bool;
    var phi_1975_: bool;
    var phi_2023_: bool;
    var phi_2039_: bool;
    var phi_2055_: bool;
    var phi_2071_: bool;
    var phi_2396_: type_28_;
    var phi_2567_: vec4<f32>;
    var phi_2568_: vec4<f32>;
    var phi_2569_: vec4<f32>;
    var phi_2570_: vec4<f32>;
    var phi_2571_: vec4<f32>;
    var phi_2572_: vec4<f32>;
    var phi_2573_: vec4<f32>;
    var phi_2574_: vec4<f32>;
    var phi_2621_: vec4<f32>;
    var phi_2634_: vec4<f32>;
    var phi_2647_: vec4<f32>;
    var phi_2660_: vec4<f32>;
    var phi_2596_: vec4<f32>;
    var phi_2609_: vec4<f32>;
    var phi_2661_: vec4<f32>;
    var phi_2662_: vec4<f32>;
    var phi_2663_: vec4<f32>;
    var phi_2664_: vec4<f32>;
    var phi_2665_: vec4<f32>;
    var phi_2666_: vec4<f32>;
    var phi_2667_: vec4<f32>;
    var phi_2668_: vec4<f32>;
    var phi_2670_: vec4<f32>;
    var phi_2671_: vec4<f32>;
    var phi_2672_: vec4<f32>;
    var phi_2673_: vec4<f32>;
    var phi_2674_: bool;
    var phi_2697_: vec4<f32>;
    var phi_2710_: vec4<f32>;
    var phi_2723_: vec4<f32>;
    var phi_2736_: vec4<f32>;
    var phi_19199_: bool;
    var phi_2738_: vec4<f32>;
    var phi_2741_: vec4<f32>;
    var phi_2743_: vec4<f32>;
    var phi_2745_: vec4<f32>;
    var phi_2747_: vec4<f32>;
    var phi_2749_: vec4<f32>;
    var phi_2751_: vec4<f32>;
    var phi_2753_: vec4<f32>;
    var phi_2755_: u32;
    var phi_2773_: f32;
    var phi_2890_: bool;
    var phi_2896_: f32;
    var phi_2897_: f32;
    var phi_2838_: f32;
    var phi_2839_: f32;
    var phi_2898_: f32;
    var phi_2909_: f32;
    var phi_3026_: bool;
    var phi_3032_: f32;
    var phi_3033_: f32;
    var phi_2974_: f32;
    var phi_2975_: f32;
    var phi_3034_: f32;
    var phi_3045_: f32;
    var phi_3163_: bool;
    var phi_3169_: f32;
    var phi_3170_: f32;
    var phi_3111_: f32;
    var phi_3112_: f32;
    var phi_3171_: f32;
    var phi_3182_: f32;
    var phi_3300_: bool;
    var phi_3306_: f32;
    var phi_3307_: f32;
    var phi_3248_: f32;
    var phi_3249_: f32;
    var phi_3308_: f32;
    var phi_3319_: f32;
    var phi_3436_: bool;
    var phi_3442_: f32;
    var phi_3443_: f32;
    var phi_3384_: f32;
    var phi_3385_: f32;
    var phi_3444_: f32;
    var phi_3458_: f32;
    var phi_3459_: f32;
    var phi_3476_: f32;
    var phi_3477_: f32;
    var phi_3478_: f32;
    var phi_3496_: bool;
    var phi_3498_: bool;
    var phi_3499_: bool;
    var phi_3517_: f32;
    var phi_3528_: f32;
    var phi_3646_: bool;
    var phi_3652_: f32;
    var phi_3653_: f32;
    var phi_3594_: f32;
    var phi_3595_: f32;
    var phi_3654_: f32;
    var phi_3772_: bool;
    var phi_3778_: f32;
    var phi_3779_: f32;
    var phi_3720_: f32;
    var phi_3721_: f32;
    var phi_3780_: f32;
    var phi_3939_: bool;
    var phi_3945_: f32;
    var phi_3946_: f32;
    var phi_3887_: f32;
    var phi_3888_: f32;
    var phi_3947_: f32;
    var phi_4075_: bool;
    var phi_4081_: f32;
    var phi_4082_: f32;
    var phi_4023_: f32;
    var phi_4024_: f32;
    var phi_4083_: f32;
    var phi_4113_: type_24_;
    var phi_4124_: f32;
    var phi_4135_: f32;
    var phi_4281_: type_24_;
    var phi_4282_: type_24_;
    var phi_4388_: type_24_;
    var phi_4390_: u32;
    var phi_4393_: type_24_;
    var phi_4493_: type_24_;
    var phi_4495_: type_24_;
    var phi_4496_: bool;
    var phi_4500_: type_24_;
    var phi_4553_: type_24_;
    var phi_4391_: u32;
    var phi_4394_: type_24_;
    var phi_19131_: bool;
    var phi_4617_: array<f32, 2>;
    var phi_4640_: array<f32, 2>;
    var phi_4698_: u32;
    var phi_4699_: u32;
    var phi_4742_: bool;
    var phi_4759_: bool;
    var phi_4781_: vec4<f32>;
    var phi_4793_: vec4<f32>;
    var phi_4813_: bool;
    var phi_4829_: vec4<f32>;
    var phi_4846_: bool;
    var phi_4862_: vec4<f32>;
    var phi_4863_: vec4<f32>;
    var phi_4864_: vec4<f32>;
    var phi_4878_: f32;
    var phi_4889_: f32;
    var phi_5007_: bool;
    var phi_5013_: f32;
    var phi_5014_: f32;
    var phi_4955_: f32;
    var phi_4956_: f32;
    var phi_5015_: f32;
    var phi_5133_: bool;
    var phi_5139_: f32;
    var phi_5140_: f32;
    var phi_5081_: f32;
    var phi_5082_: f32;
    var phi_5141_: f32;
    var phi_5300_: bool;
    var phi_5306_: f32;
    var phi_5307_: f32;
    var phi_5248_: f32;
    var phi_5249_: f32;
    var phi_5308_: f32;
    var phi_5436_: bool;
    var phi_5442_: f32;
    var phi_5443_: f32;
    var phi_5384_: f32;
    var phi_5385_: f32;
    var phi_5444_: f32;
    var phi_5474_: type_24_;
    var phi_5485_: f32;
    var phi_5496_: f32;
    var phi_5642_: type_24_;
    var phi_5643_: type_24_;
    var phi_5749_: type_24_;
    var phi_5751_: u32;
    var phi_5754_: type_24_;
    var phi_5854_: type_24_;
    var phi_5856_: type_24_;
    var phi_5857_: bool;
    var phi_5861_: type_24_;
    var phi_5914_: type_24_;
    var phi_5752_: u32;
    var phi_5755_: type_24_;
    var phi_19424_: bool;
    var phi_5978_: array<f32, 2>;
    var phi_6001_: array<f32, 2>;
    var phi_6059_: u32;
    var phi_6060_: u32;
    var phi_6103_: bool;
    var phi_6120_: bool;
    var phi_6142_: vec4<f32>;
    var phi_6154_: vec4<f32>;
    var phi_6174_: bool;
    var phi_6190_: vec4<f32>;
    var phi_6207_: bool;
    var phi_6223_: vec4<f32>;
    var phi_6224_: vec4<f32>;
    var phi_6225_: vec4<f32>;
    var phi_19547_: bool;
    var phi_6226_: vec4<f32>;
    var phi_6227_: vec4<f32>;
    var phi_6228_: vec4<f32>;
    var phi_6229_: vec4<f32>;
    var phi_19546_: bool;
    var phi_6230_: vec4<f32>;
    var phi_6231_: vec4<f32>;
    var phi_6232_: vec4<f32>;
    var phi_6233_: vec4<f32>;
    var phi_6234_: vec4<f32>;
    var phi_6235_: vec4<f32>;
    var phi_6236_: vec4<f32>;
    var phi_6237_: vec4<f32>;
    var phi_19545_: bool;
    var phi_6238_: vec4<f32>;
    var phi_6239_: vec4<f32>;
    var phi_6240_: vec4<f32>;
    var phi_6241_: vec4<f32>;
    var phi_6242_: vec4<f32>;
    var phi_6243_: vec4<f32>;
    var phi_6244_: vec4<f32>;
    var phi_6245_: vec4<f32>;
    var phi_6246_: bool;
    var phi_6594_: f32;
    var phi_6605_: f32;
    var phi_6617_: f32;
    var phi_6628_: f32;
    var phi_6641_: f32;
    var phi_6646_: f32;
    var phi_6651_: f32;
    var phi_6656_: f32;
    var phi_6681_: f32;
    var phi_6682_: f32;
    var phi_6683_: f32;
    var phi_6684_: f32;
    var phi_6685_: f32;
    var phi_6686_: f32;
    var phi_6687_: f32;
    var phi_6688_: f32;
    var phi_6717_: f32;
    var phi_6720_: f32;
    var phi_6722_: f32;
    var phi_6724_: f32;
    var phi_6726_: u32;
    var phi_6728_: f32;
    var phi_6730_: f32;
    var phi_6732_: f32;
    var phi_6734_: f32;
    var phi_6795_: f32;
    var phi_6796_: f32;
    var phi_6797_: f32;
    var phi_6798_: f32;
    var phi_6718_: f32;
    var phi_6721_: f32;
    var phi_6723_: f32;
    var phi_6725_: f32;
    var phi_6727_: u32;
    var phi_6729_: f32;
    var phi_6731_: f32;
    var phi_6733_: f32;
    var phi_6735_: f32;
    var phi_19531_: bool;
    var phi_6878_: array<f32, 2>;
    var phi_6879_: array<f32, 2>;
    var phi_6889_: u32;
    var phi_6972_: vec4<f32>;
    var phi_6984_: vec4<f32>;
    var phi_6996_: vec4<f32>;
    var phi_7008_: vec4<f32>;
    var phi_7028_: bool;
    var phi_7044_: vec4<f32>;
    var phi_7061_: bool;
    var phi_7077_: vec4<f32>;
    var phi_7094_: bool;
    var phi_7110_: vec4<f32>;
    var phi_7127_: bool;
    var phi_7143_: vec4<f32>;
    var phi_7144_: vec4<f32>;
    var phi_7145_: vec4<f32>;
    var phi_7146_: vec4<f32>;
    var phi_7147_: vec4<f32>;
    var phi_6279_: f32;
    var phi_6290_: f32;
    var phi_6303_: f32;
    var phi_6308_: f32;
    var phi_6325_: f32;
    var phi_6326_: f32;
    var phi_6327_: f32;
    var phi_6328_: f32;
    var phi_6343_: f32;
    var phi_6346_: f32;
    var phi_6348_: f32;
    var phi_6350_: f32;
    var phi_6352_: u32;
    var phi_6354_: f32;
    var phi_6356_: f32;
    var phi_6393_: f32;
    var phi_6394_: f32;
    var phi_6344_: f32;
    var phi_6347_: f32;
    var phi_6349_: f32;
    var phi_6351_: f32;
    var phi_6353_: u32;
    var phi_6355_: f32;
    var phi_6357_: f32;
    var phi_19568_: bool;
    var phi_6443_: array<f32, 2>;
    var phi_6453_: u32;
    var phi_6500_: vec4<f32>;
    var phi_6512_: vec4<f32>;
    var phi_6532_: bool;
    var phi_6548_: vec4<f32>;
    var phi_6565_: bool;
    var phi_6581_: vec4<f32>;
    var phi_6582_: vec4<f32>;
    var phi_6583_: vec4<f32>;
    var phi_19581_: bool;
    var phi_7148_: vec4<f32>;
    var phi_7149_: vec4<f32>;
    var phi_7150_: vec4<f32>;
    var phi_7151_: vec4<f32>;
    var phi_7152_: vec4<f32>;
    var phi_7153_: vec4<f32>;
    var phi_7154_: vec4<f32>;
    var phi_7155_: vec4<f32>;
    var phi_19580_: bool;
    var phi_7156_: vec4<f32>;
    var phi_7157_: vec4<f32>;
    var phi_7158_: vec4<f32>;
    var phi_7159_: vec4<f32>;
    var phi_7160_: vec4<f32>;
    var phi_7161_: vec4<f32>;
    var phi_7162_: vec4<f32>;
    var phi_7163_: vec4<f32>;
    var phi_19579_: bool;
    var phi_2739_: vec4<f32>;
    var phi_2742_: vec4<f32>;
    var phi_2744_: vec4<f32>;
    var phi_2746_: vec4<f32>;
    var phi_2748_: vec4<f32>;
    var phi_2750_: vec4<f32>;
    var phi_2752_: vec4<f32>;
    var phi_2754_: vec4<f32>;
    var phi_2756_: u32;
    var phi_19578_: bool;
    var phi_7269_: vec4<f32>;
    var phi_7285_: vec4<f32>;
    var phi_7286_: vec4<f32>;
    var local_2_: vec4<f32>;
    var local_3_: vec4<f32>;
    var local_4_: vec4<f32>;
    var local_5_: vec4<f32>;
    var local_6_: vec4<f32>;
    var local_7_: vec4<f32>;
    var local_8_: vec4<f32>;
    var local_9_: vec4<f32>;
    var phi_7341_: bool;
    var phi_7357_: bool;
    var phi_7373_: bool;
    var phi_7389_: bool;
    var local_10_: vec4<f32>;
    var local_11_: vec4<f32>;
    var local_12_: vec4<f32>;
    var local_13_: vec4<f32>;
    var local_14_: vec4<f32>;
    var local_15_: vec4<f32>;
    var local_16_: vec4<f32>;
    var local_17_: vec4<f32>;
    var phi_7452_: bool;
    var phi_7468_: bool;
    var phi_7484_: bool;
    var phi_7500_: bool;
    var phi_7507_: vec4<f32>;
    var phi_7518_: bool;
    var phi_7534_: bool;
    var phi_7550_: bool;
    var phi_7566_: bool;
    var phi_7653_: bool;
    var phi_7670_: bool;
    var phi_7687_: bool;
    var phi_7704_: bool;
    var phi_7720_: bool;
    var phi_7736_: bool;
    var phi_7752_: bool;
    var phi_7768_: bool;
    var phi_7828_: bool;
    var phi_7844_: bool;
    var phi_7860_: bool;
    var phi_7876_: bool;
    var phi_7892_: bool;
    var phi_7908_: bool;
    var phi_7924_: bool;
    var phi_7940_: bool;
    var phi_8000_: bool;
    var phi_8016_: bool;
    var phi_8032_: bool;
    var phi_8048_: bool;
    var phi_8059_: bool;
    var phi_8176_: bool;
    var phi_8182_: f32;
    var phi_8183_: f32;
    var phi_8124_: f32;
    var phi_8125_: f32;
    var phi_8184_: f32;
    var phi_8227_: f32;
    var phi_8414_: type_30_;
    var local_18_: vec4<f32>;
    var local_19_: vec4<f32>;
    var local_20_: vec4<f32>;
    var local_21_: vec4<f32>;
    var local_22_: vec4<f32>;
    var local_23_: vec4<f32>;
    var local_24_: vec4<f32>;
    var local_25_: vec4<f32>;
    var phi_8539_: vec4<f32>;
    var phi_8540_: vec4<f32>;
    var phi_8541_: vec4<f32>;
    var phi_8559_: vec4<f32>;
    var phi_8574_: vec4<f32>;
    var phi_8592_: vec4<f32>;
    var phi_8620_: vec4<f32>;
    var phi_8636_: vec4<f32>;
    var phi_8637_: vec4<f32>;
    var phi_8638_: vec4<f32>;
    var phi_8639_: vec4<f32>;
    var phi_8640_: vec4<f32>;
    var phi_8641_: vec4<f32>;
    var phi_7185_: vec4<f32>;
    var phi_7198_: vec4<f32>;
    var phi_7211_: vec4<f32>;
    var phi_7227_: vec4<f32>;
    var phi_7240_: vec4<f32>;
    var phi_7253_: vec4<f32>;
    var phi_7254_: vec4<f32>;
    var phi_7255_: vec4<f32>;
    var phi_7256_: vec4<f32>;
    var phi_8642_: vec4<f32>;
    var phi_8643_: vec4<f32>;
    var phi_8644_: vec4<f32>;
    var phi_8645_: vec4<f32>;
    var phi_8646_: vec4<f32>;
    var phi_8647_: vec4<f32>;
    var phi_8648_: vec4<f32>;
    var phi_8649_: vec4<f32>;
    var phi_8650_: vec4<f32>;
    var phi_8651_: f32;
    var phi_8652_: array<vec4<f32>, 4>;
    var phi_8653_: vec4<f32>;
    var phi_8654_: vec4<f32>;
    var phi_8655_: vec4<f32>;
    var phi_8656_: vec4<f32>;
    var phi_8657_: vec4<f32>;
    var phi_8658_: vec4<f32>;
    var phi_8659_: vec4<f32>;
    var phi_8660_: vec4<f32>;
    var phi_8661_: vec4<f32>;
    var phi_8662_: vec4<f32>;
    var phi_8663_: vec4<f32>;
    var phi_8664_: f32;
    var phi_8665_: array<vec4<f32>, 4>;
    var phi_8666_: vec4<f32>;
    var phi_8667_: vec4<f32>;
    var phi_19681_: bool;
    var phi_8669_: vec4<f32>;
    var phi_8672_: vec4<f32>;
    var phi_8674_: vec4<f32>;
    var phi_8676_: vec4<f32>;
    var phi_8678_: vec4<f32>;
    var phi_8680_: vec4<f32>;
    var phi_8682_: vec4<f32>;
    var phi_8684_: vec4<f32>;
    var phi_8686_: vec4<f32>;
    var phi_8688_: vec4<f32>;
    var phi_8690_: vec4<f32>;
    var phi_8692_: u32;
    var phi_8710_: f32;
    var phi_8827_: bool;
    var phi_8833_: f32;
    var phi_8834_: f32;
    var phi_8775_: f32;
    var phi_8776_: f32;
    var phi_8835_: f32;
    var phi_8846_: f32;
    var phi_8963_: bool;
    var phi_8969_: f32;
    var phi_8970_: f32;
    var phi_8911_: f32;
    var phi_8912_: f32;
    var phi_8971_: f32;
    var phi_8982_: f32;
    var phi_9100_: bool;
    var phi_9106_: f32;
    var phi_9107_: f32;
    var phi_9048_: f32;
    var phi_9049_: f32;
    var phi_9108_: f32;
    var phi_9119_: f32;
    var phi_9237_: bool;
    var phi_9243_: f32;
    var phi_9244_: f32;
    var phi_9185_: f32;
    var phi_9186_: f32;
    var phi_9245_: f32;
    var phi_9256_: f32;
    var phi_9373_: bool;
    var phi_9379_: f32;
    var phi_9380_: f32;
    var phi_9321_: f32;
    var phi_9322_: f32;
    var phi_9381_: f32;
    var phi_9395_: f32;
    var phi_9396_: f32;
    var phi_9410_: f32;
    var phi_9411_: f32;
    var phi_9529_: bool;
    var phi_9535_: f32;
    var phi_9536_: f32;
    var phi_9477_: f32;
    var phi_9478_: f32;
    var phi_9537_: f32;
    var phi_9655_: bool;
    var phi_9661_: f32;
    var phi_9662_: f32;
    var phi_9603_: f32;
    var phi_9604_: f32;
    var phi_9663_: f32;
    var phi_9672_: bool;
    var phi_9709_: bool;
    var phi_9826_: bool;
    var phi_9832_: f32;
    var phi_9833_: f32;
    var phi_9774_: f32;
    var phi_9775_: f32;
    var phi_9834_: f32;
    var phi_9847_: bool;
    var phi_9964_: bool;
    var phi_9970_: f32;
    var phi_9971_: f32;
    var phi_9912_: f32;
    var phi_9913_: f32;
    var phi_9972_: f32;
    var phi_10002_: f32;
    var phi_10013_: f32;
    var phi_10024_: f32;
    var phi_10043_: type_24_;
    var phi_10070_: vec4<f32>;
    var phi_10074_: array<f32, 2>;
    var phi_10219_: type_24_;
    var phi_10220_: type_24_;
    var phi_10326_: type_24_;
    var phi_10328_: u32;
    var phi_10331_: type_24_;
    var phi_10432_: type_24_;
    var phi_10434_: type_24_;
    var phi_10435_: bool;
    var phi_10439_: type_24_;
    var phi_10492_: type_24_;
    var phi_10329_: u32;
    var phi_10332_: type_24_;
    var phi_19614_: bool;
    var phi_10550_: type_24_;
    var phi_10601_: type_24_;
    var phi_10712_: f32;
    var local_26_: vec4<f32>;
    var local_27_: vec4<f32>;
    var local_28_: vec4<f32>;
    var local_29_: vec4<f32>;
    var phi_10723_: f32;
    var local_30_: vec4<f32>;
    var local_31_: vec4<f32>;
    var local_32_: vec4<f32>;
    var local_33_: vec4<f32>;
    var phi_10734_: f32;
    var phi_10745_: f32;
    var phi_10756_: f32;
    var phi_10767_: f32;
    var phi_10825_: f32;
    var phi_10830_: f32;
    var phi_10839_: type_21_;
    var phi_10859_: vec4<f32>;
    var phi_10871_: vec4<f32>;
    var phi_10883_: vec4<f32>;
    var phi_10903_: vec4<f32>;
    var phi_10923_: vec4<f32>;
    var phi_10943_: vec4<f32>;
    var phi_10963_: vec4<f32>;
    var phi_10983_: vec4<f32>;
    var phi_10984_: vec4<f32>;
    var phi_10985_: vec4<f32>;
    var phi_10986_: vec4<f32>;
    var phi_10987_: vec4<f32>;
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
    var phi_11016_: f32;
    var phi_11017_: f32;
    var phi_11031_: f32;
    var phi_11032_: f32;
    var phi_11150_: bool;
    var phi_11156_: f32;
    var phi_11157_: f32;
    var phi_11098_: f32;
    var phi_11099_: f32;
    var phi_11158_: f32;
    var phi_11276_: bool;
    var phi_11282_: f32;
    var phi_11283_: f32;
    var phi_11224_: f32;
    var phi_11225_: f32;
    var phi_11284_: f32;
    var phi_11293_: bool;
    var phi_11330_: bool;
    var phi_11447_: bool;
    var phi_11453_: f32;
    var phi_11454_: f32;
    var phi_11395_: f32;
    var phi_11396_: f32;
    var phi_11455_: f32;
    var phi_11468_: bool;
    var phi_11585_: bool;
    var phi_11591_: f32;
    var phi_11592_: f32;
    var phi_11533_: f32;
    var phi_11534_: f32;
    var phi_11593_: f32;
    var phi_11623_: f32;
    var phi_11634_: f32;
    var phi_11645_: f32;
    var phi_11664_: type_24_;
    var phi_11691_: vec4<f32>;
    var phi_11695_: array<f32, 2>;
    var phi_11840_: type_24_;
    var phi_11841_: type_24_;
    var phi_11947_: type_24_;
    var phi_11949_: u32;
    var phi_11952_: type_24_;
    var phi_12053_: type_24_;
    var phi_12055_: type_24_;
    var phi_12056_: bool;
    var phi_12060_: type_24_;
    var phi_12113_: type_24_;
    var phi_11950_: u32;
    var phi_11953_: type_24_;
    var phi_19904_: bool;
    var phi_12171_: type_24_;
    var phi_12222_: type_24_;
    var phi_12333_: f32;
    var local_34_: vec4<f32>;
    var local_35_: vec4<f32>;
    var local_36_: vec4<f32>;
    var local_37_: vec4<f32>;
    var phi_12344_: f32;
    var local_38_: vec4<f32>;
    var local_39_: vec4<f32>;
    var local_40_: vec4<f32>;
    var local_41_: vec4<f32>;
    var phi_12355_: f32;
    var phi_12366_: f32;
    var phi_12377_: f32;
    var phi_12388_: f32;
    var phi_12446_: f32;
    var phi_12451_: f32;
    var phi_12460_: type_21_;
    var phi_12480_: vec4<f32>;
    var phi_12492_: vec4<f32>;
    var phi_12504_: vec4<f32>;
    var phi_12524_: vec4<f32>;
    var phi_12544_: vec4<f32>;
    var phi_12564_: vec4<f32>;
    var phi_12584_: vec4<f32>;
    var phi_12604_: vec4<f32>;
    var phi_12605_: vec4<f32>;
    var phi_12606_: vec4<f32>;
    var phi_12607_: vec4<f32>;
    var phi_12608_: vec4<f32>;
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
    var phi_20027_: bool;
    var phi_12621_: vec4<f32>;
    var phi_12622_: vec4<f32>;
    var phi_12623_: vec4<f32>;
    var phi_12624_: vec4<f32>;
    var phi_12625_: vec4<f32>;
    var phi_12626_: vec4<f32>;
    var phi_12627_: vec4<f32>;
    var phi_12628_: vec4<f32>;
    var phi_20026_: bool;
    var phi_8670_: vec4<f32>;
    var phi_8673_: vec4<f32>;
    var phi_8675_: vec4<f32>;
    var phi_8677_: vec4<f32>;
    var phi_8679_: vec4<f32>;
    var phi_8681_: vec4<f32>;
    var phi_8683_: vec4<f32>;
    var phi_8685_: vec4<f32>;
    var phi_8687_: vec4<f32>;
    var phi_8689_: vec4<f32>;
    var phi_8691_: vec4<f32>;
    var phi_8693_: u32;
    var phi_20025_: bool;
    var local_42_: vec4<f32>;
    var phi_13183_: bool;
    var local_43_: vec4<f32>;
    var phi_13200_: bool;
    var local_44_: vec4<f32>;
    var phi_13217_: bool;
    var local_45_: vec4<f32>;
    var phi_13234_: bool;
    var local_46_: vec4<f32>;
    var phi_13266_: bool;
    var local_47_: vec4<f32>;
    var phi_13283_: bool;
    var local_48_: vec4<f32>;
    var phi_13300_: bool;
    var local_49_: vec4<f32>;
    var phi_13317_: bool;
    var phi_12805_: bool;
    var phi_12822_: bool;
    var phi_12839_: bool;
    var phi_12856_: bool;
    var phi_12873_: bool;
    var phi_12890_: bool;
    var local_50_: vec4<f32>;
    var local_51_: vec4<f32>;
    var local_52_: vec4<f32>;
    var local_53_: vec4<f32>;
    var local_54_: vec4<f32>;
    var local_55_: vec4<f32>;
    var local_56_: vec4<f32>;
    var local_57_: vec4<f32>;
    var phi_13010_: bool;
    var phi_13028_: bool;
    var phi_13046_: bool;
    var phi_13064_: bool;
    var phi_13083_: bool;
    var phi_13101_: bool;
    var phi_12656_: bool;
    var phi_12673_: bool;
    var phi_12690_: bool;
    var local_58_: vec4<f32>;
    var local_59_: vec4<f32>;
    var local_60_: vec4<f32>;
    var local_61_: vec4<f32>;
    var phi_12721_: bool;
    var phi_12752_: bool;
    var phi_12783_: bool;
    var local_62_: vec4<f32>;
    var local_63_: vec4<f32>;
    var local_64_: vec4<f32>;
    var phi_13139_: type_31_;
    var phi_13334_: vec4<f32>;
    var phi_13335_: vec4<f32>;
    var phi_13336_: vec4<f32>;
    var phi_13337_: vec4<f32>;
    var phi_13338_: vec4<f32>;
    var phi_13339_: vec4<f32>;
    var local_65_: vec4<f32>;
    var phi_13519_: bool;
    var local_66_: vec4<f32>;
    var phi_13536_: bool;
    var local_67_: vec4<f32>;
    var phi_13553_: bool;
    var local_68_: vec4<f32>;
    var phi_13570_: bool;
    var local_69_: vec4<f32>;
    var phi_13599_: bool;
    var local_70_: vec4<f32>;
    var phi_13616_: bool;
    var local_71_: vec4<f32>;
    var phi_13633_: bool;
    var local_72_: vec4<f32>;
    var phi_13650_: bool;
    var local_73_: vec4<f32>;
    var phi_13679_: bool;
    var local_74_: vec4<f32>;
    var phi_13696_: bool;
    var local_75_: vec4<f32>;
    var phi_13713_: bool;
    var local_76_: vec4<f32>;
    var phi_13730_: bool;
    var local_77_: vec4<f32>;
    var phi_13759_: bool;
    var local_78_: vec4<f32>;
    var phi_13776_: bool;
    var local_79_: vec4<f32>;
    var phi_13793_: bool;
    var local_80_: vec4<f32>;
    var phi_13810_: bool;
    var local_81_: vec4<f32>;
    var phi_13360_: bool;
    var local_82_: vec4<f32>;
    var phi_13377_: bool;
    var local_83_: vec4<f32>;
    var phi_13394_: bool;
    var local_84_: vec4<f32>;
    var phi_13411_: bool;
    var local_85_: vec4<f32>;
    var phi_13440_: bool;
    var local_86_: vec4<f32>;
    var phi_13457_: bool;
    var local_87_: vec4<f32>;
    var phi_13474_: bool;
    var local_88_: vec4<f32>;
    var phi_13491_: bool;
    var phi_13827_: vec4<f32>;
    var phi_13828_: vec4<f32>;
    var phi_13829_: vec4<f32>;
    var phi_13830_: vec4<f32>;
    var phi_13831_: vec4<f32>;
    var phi_13832_: vec4<f32>;
    var local_89_: vec4<f32>;
    var local_90_: vec4<f32>;
    var local_91_: vec4<f32>;
    var local_92_: vec4<f32>;
    var phi_13852_: bool;
    var phi_13868_: bool;
    var phi_13884_: bool;
    var phi_13900_: bool;
    var phi_13934_: u32;
    var phi_13935_: u32;
    var phi_20054_: bool;
    var phi_14035_: bool;
    var phi_14053_: bool;
    var phi_14071_: bool;
    var phi_14089_: bool;
    var local_93_: vec4<f32>;
    var local_94_: vec4<f32>;
    var local_95_: vec4<f32>;
    var local_96_: vec4<f32>;
    var phi_14126_: bool;
    var phi_14142_: bool;
    var phi_14158_: bool;
    var phi_14174_: bool;
    var phi_14208_: u32;
    var phi_14209_: u32;
    var phi_20183_: bool;
    var phi_14309_: bool;
    var phi_14327_: bool;
    var phi_14345_: bool;
    var phi_14363_: bool;
    var local_97_: vec4<f32>;
    var local_98_: vec4<f32>;
    var local_99_: vec4<f32>;
    var local_100_: vec4<f32>;
    var phi_14403_: bool;
    var phi_14419_: bool;
    var phi_14435_: bool;
    var phi_14451_: bool;
    var phi_14485_: u32;
    var phi_14486_: u32;
    var phi_20205_: bool;
    var phi_14586_: bool;
    var phi_14604_: bool;
    var phi_14622_: bool;
    var phi_14640_: bool;
    var local_101_: vec4<f32>;
    var local_102_: vec4<f32>;
    var local_103_: vec4<f32>;
    var local_104_: vec4<f32>;
    var phi_14677_: bool;
    var phi_14693_: bool;
    var phi_14709_: bool;
    var phi_14725_: bool;
    var phi_14759_: u32;
    var phi_14760_: u32;
    var phi_20227_: bool;
    var phi_14860_: bool;
    var phi_14878_: bool;
    var phi_14896_: bool;
    var phi_14914_: bool;
    var local_105_: vec4<f32>;
    var local_106_: vec4<f32>;
    var local_107_: vec4<f32>;
    var local_108_: vec4<f32>;
    var phi_14951_: bool;
    var phi_14967_: bool;
    var phi_14983_: bool;
    var phi_14999_: bool;
    var phi_15033_: u32;
    var phi_15034_: u32;
    var phi_20249_: bool;
    var phi_15134_: bool;
    var phi_15152_: bool;
    var phi_15170_: bool;
    var phi_15188_: bool;
    var phi_20283_: bool;
    var phi_15229_: bool;
    var phi_15245_: bool;
    var phi_15261_: bool;
    var phi_15277_: bool;
    var phi_15311_: u32;
    var phi_15312_: u32;
    var phi_20271_: bool;
    var phi_15412_: bool;
    var phi_15430_: bool;
    var phi_15448_: bool;
    var phi_15466_: bool;
    var phi_15503_: bool;
    var phi_15519_: bool;
    var phi_15535_: bool;
    var phi_15551_: bool;
    var phi_15585_: u32;
    var phi_15586_: u32;
    var phi_20294_: bool;
    var phi_15686_: bool;
    var phi_15704_: bool;
    var phi_15722_: bool;
    var phi_15740_: bool;
    var phi_15777_: bool;
    var phi_15793_: bool;
    var phi_15809_: bool;
    var phi_15825_: bool;
    var phi_15859_: u32;
    var phi_15860_: u32;
    var phi_20316_: bool;
    var phi_15960_: bool;
    var phi_15978_: bool;
    var phi_15996_: bool;
    var phi_16014_: bool;
    var phi_16052_: bool;
    var phi_16068_: bool;
    var phi_16084_: bool;
    var phi_16100_: bool;
    var phi_16134_: u32;
    var phi_16135_: u32;
    var phi_20338_: bool;
    var phi_16235_: bool;
    var phi_16253_: bool;
    var phi_16271_: bool;
    var phi_16289_: bool;
    var phi_16327_: bool;
    var phi_16343_: bool;
    var phi_16359_: bool;
    var phi_16375_: bool;
    var phi_16409_: u32;
    var phi_16410_: u32;
    var phi_20360_: bool;
    var phi_16510_: bool;
    var phi_16528_: bool;
    var phi_16546_: bool;
    var phi_16564_: bool;
    var phi_16602_: bool;
    var phi_16618_: bool;
    var phi_16634_: bool;
    var phi_16650_: bool;
    var phi_16684_: u32;
    var phi_16685_: u32;
    var phi_20382_: bool;
    var phi_16785_: bool;
    var phi_16803_: bool;
    var phi_16821_: bool;
    var phi_16839_: bool;
    var phi_16877_: bool;
    var phi_16893_: bool;
    var phi_16909_: bool;
    var phi_16925_: bool;
    var phi_16959_: u32;
    var phi_16960_: u32;
    var phi_20404_: bool;
    var phi_17060_: bool;
    var phi_17078_: bool;
    var phi_17096_: bool;
    var phi_17114_: bool;
    var phi_17147_: bool;
    var phi_17229_: u32;
    var phi_17230_: u32;
    var phi_20426_: bool;
    var phi_17330_: bool;
    var phi_17348_: bool;
    var phi_17366_: bool;
    var phi_17384_: bool;
    var phi_20460_: bool;
    var phi_17425_: bool;
    var phi_17441_: bool;
    var phi_17457_: bool;
    var phi_17473_: bool;
    var phi_17507_: u32;
    var phi_17508_: u32;
    var phi_20448_: bool;
    var phi_17608_: bool;
    var phi_17626_: bool;
    var phi_17644_: bool;
    var phi_17662_: bool;
    var phi_17699_: bool;
    var phi_17715_: bool;
    var phi_17731_: bool;
    var phi_17747_: bool;
    var phi_17781_: u32;
    var phi_17782_: u32;
    var phi_20471_: bool;
    var phi_17882_: bool;
    var phi_17900_: bool;
    var phi_17918_: bool;
    var phi_17936_: bool;
    var phi_17973_: bool;
    var phi_17989_: bool;
    var phi_18005_: bool;
    var phi_18021_: bool;
    var phi_18055_: u32;
    var phi_18056_: u32;
    var phi_20493_: bool;
    var phi_18156_: bool;
    var phi_18174_: bool;
    var phi_18192_: bool;
    var phi_18210_: bool;
    var phi_18247_: bool;
    var phi_18263_: bool;
    var phi_18279_: bool;
    var phi_18295_: bool;
    var phi_18329_: u32;
    var phi_18330_: u32;
    var phi_20515_: bool;
    var phi_18430_: bool;
    var phi_18448_: bool;
    var phi_18466_: bool;
    var phi_18484_: bool;
    var phi_18521_: bool;
    var phi_18537_: bool;
    var phi_18553_: bool;
    var phi_18569_: bool;
    var phi_18603_: u32;
    var phi_18604_: u32;
    var phi_20537_: bool;
    var phi_18704_: bool;
    var phi_18722_: bool;
    var phi_18740_: bool;
    var phi_18758_: bool;
    var phi_18795_: bool;
    var phi_18811_: bool;
    var phi_18827_: bool;
    var phi_18843_: bool;
    var phi_18877_: u32;
    var phi_18878_: u32;
    var phi_20559_: bool;
    var phi_18978_: bool;
    var phi_18996_: bool;
    var phi_19014_: bool;
    var phi_19032_: bool;
    var phi_188_: vec4<f32>;
    var phi_201_: vec4<f32>;
    var phi_214_: vec4<f32>;
    var phi_227_: vec4<f32>;
    var phi_240_: vec4<f32>;
    var phi_253_: vec4<f32>;
    var phi_266_: vec4<f32>;
    var phi_279_: vec4<f32>;
    var phi_20588_: bool;
    var phi_285_: vec4<f32>;
    var phi_288_: vec4<f32>;
    var phi_290_: vec4<f32>;
    var phi_292_: vec4<f32>;
    var phi_294_: u32;
    var phi_20587_: bool;
    var phi_303_: vec4<f32>;
    var phi_306_: vec4<f32>;
    var phi_308_: vec4<f32>;
    var phi_310_: vec4<f32>;
    var phi_312_: u32;
    var phi_354_: u32;
    var phi_389_: vec4<f32>;
    var phi_402_: vec4<f32>;
    var phi_355_: u32;
    var phi_20581_: bool;
    var phi_611_: f32;
    var phi_622_: f32;
    var phi_588_: f32;
    var phi_599_: f32;
    var phi_624_: array<f32, 2>;
    var phi_749_: type_24_;
    var phi_750_: type_24_;
    var phi_856_: type_24_;
    var phi_858_: u32;
    var phi_861_: type_24_;
    var phi_962_: type_24_;
    var phi_964_: type_24_;
    var phi_965_: bool;
    var phi_969_: type_24_;
    var phi_1022_: type_24_;
    var phi_859_: u32;
    var phi_862_: type_24_;
    var phi_20598_: bool;
    var phi_1080_: type_24_;
    var phi_1131_: type_24_;
    var phi_1288_: u32;
    var phi_1347_: bool;
    var phi_1371_: bool;
    var phi_1289_: u32;
    var phi_20614_: bool;
    var phi_1473_: bool;
    var phi_1489_: vec4<f32>;
    var phi_1500_: bool;
    var phi_1516_: vec4<f32>;
    var phi_1419_: bool;
    var phi_1435_: vec4<f32>;
    var phi_1446_: bool;
    var phi_1462_: vec4<f32>;
    var phi_1517_: vec4<f32>;
    var phi_1518_: vec4<f32>;
    var phi_1519_: vec4<f32>;
    var phi_1520_: vec4<f32>;
    var phi_1521_: vec4<f32>;
    var phi_1522_: vec4<f32>;
    var phi_1523_: vec4<f32>;
    var phi_1524_: vec4<f32>;
    var phi_20626_: bool;
    var phi_304_: vec4<f32>;
    var phi_307_: vec4<f32>;
    var phi_309_: vec4<f32>;
    var phi_311_: vec4<f32>;
    var phi_313_: u32;
    var phi_20625_: bool;
    var phi_20642_: bool;
    var phi_286_: vec4<f32>;
    var phi_289_: vec4<f32>;
    var phi_291_: vec4<f32>;
    var phi_293_: vec4<f32>;
    var phi_295_: u32;
    var phi_20641_: bool;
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
            let _e89_ = wg_id_1_;
            let _e90_ = local_id_1_;
            let _e92_ = arrayLength((&inputs.member));
            let _e94_ = arrayLength((&mod_inputs.member));
            let _e96_ = arrayLength((&stage_params.member));
            let _e98_ = arrayLength((&tile_checkpoints.member));
            let _e100_ = arrayLength((&upstream_adjs.member));
            let _e102_ = arrayLength((&downstream_adjs.member));
            let _e104_ = arrayLength((&param_grads.member));
            let _e106_ = arrayLength((&tile_adj_boundaries.member));
            let _e108_ = (_e90_.x & 255u);
            let _e113_ = uniforms.member.member_2_;
            let _e116_ = uniforms.member.member_3_;
            let _e119_ = uniforms.member.member;
            let _e122_ = uniforms.member.member_1_;
            if (_e89_.y >= _e113_) {
            } else {
                if (_e89_.z >= _e116_) {
                } else {
                    if (_e122_ == 0u) {
                    } else {
                        if (_e119_ == 0u) {
                        } else {
                            let _e128_ = ((_e89_.z * _e113_) + _e89_.y);
                            let _e129_ = (_e116_ * _e113_);
                            let _e132_ = uniforms.member.member_7_;
                            let _e134_ = ((_e132_ & 1u) != 0u);
                            let _e137_ = uniforms.member.member_5_;
                            if (_e137_ == 1u) {
                                let _e9264_ = (_e128_ * 8u);
                                let _e9265_ = (_e9264_ < _e106_);
                                if _e9265_ {
                                    if _e9265_ {
                                    } else {
                                        break;
                                    }
                                    let _e9268_ = tile_adj_boundaries.member[_e9264_];
                                    phi_188_ = _e9268_;
                                } else {
                                    phi_188_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9270_ = phi_188_;
                                let _e9271_ = (_e9264_ + 1u);
                                let _e9272_ = (_e9271_ < _e106_);
                                if _e9272_ {
                                    if _e9272_ {
                                    } else {
                                        break;
                                    }
                                    let _e9275_ = tile_adj_boundaries.member[_e9271_];
                                    phi_201_ = _e9275_;
                                } else {
                                    phi_201_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9277_ = phi_201_;
                                let _e9278_ = (_e9264_ + 2u);
                                let _e9279_ = (_e9278_ < _e106_);
                                if _e9279_ {
                                    if _e9279_ {
                                    } else {
                                        break;
                                    }
                                    let _e9282_ = tile_adj_boundaries.member[_e9278_];
                                    phi_214_ = _e9282_;
                                } else {
                                    phi_214_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9284_ = phi_214_;
                                let _e9285_ = (_e9264_ + 3u);
                                let _e9286_ = (_e9285_ < _e106_);
                                if _e9286_ {
                                    if _e9286_ {
                                    } else {
                                        break;
                                    }
                                    let _e9289_ = tile_adj_boundaries.member[_e9285_];
                                    phi_227_ = _e9289_;
                                } else {
                                    phi_227_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9291_ = phi_227_;
                                let _e9292_ = (_e9264_ + 4u);
                                let _e9293_ = (_e9292_ < _e106_);
                                if _e9293_ {
                                    if _e9293_ {
                                    } else {
                                        break;
                                    }
                                    let _e9296_ = tile_adj_boundaries.member[_e9292_];
                                    phi_240_ = _e9296_;
                                } else {
                                    phi_240_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9298_ = phi_240_;
                                let _e9299_ = (_e9264_ + 5u);
                                let _e9300_ = (_e9299_ < _e106_);
                                if _e9300_ {
                                    if _e9300_ {
                                    } else {
                                        break;
                                    }
                                    let _e9303_ = tile_adj_boundaries.member[_e9299_];
                                    phi_253_ = _e9303_;
                                } else {
                                    phi_253_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9305_ = phi_253_;
                                let _e9306_ = (_e9264_ + 6u);
                                let _e9307_ = (_e9306_ < _e106_);
                                if _e9307_ {
                                    if _e9307_ {
                                    } else {
                                        break;
                                    }
                                    let _e9310_ = tile_adj_boundaries.member[_e9306_];
                                    phi_266_ = _e9310_;
                                } else {
                                    phi_266_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9312_ = phi_266_;
                                let _e9313_ = (_e9264_ + 7u);
                                let _e9314_ = (_e9313_ < _e106_);
                                if _e9314_ {
                                    if _e9314_ {
                                    } else {
                                        break;
                                    }
                                    let _e9317_ = tile_adj_boundaries.member[_e9313_];
                                    phi_279_ = _e9317_;
                                } else {
                                    phi_279_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9319_ = phi_279_;
                                phi_20588_ = false;
                                phi_285_ = _e9319_;
                                phi_288_ = _e9312_;
                                phi_290_ = _e9305_;
                                phi_292_ = _e9298_;
                                phi_294_ = 0u;
                                loop {
                                    let _e9322_ = phi_20588_;
                                    let _e9324_ = phi_285_;
                                    let _e9326_ = phi_288_;
                                    let _e9328_ = phi_290_;
                                    let _e9330_ = phi_292_;
                                    let _e9332_ = phi_294_;
                                    local_109_ = _e9330_;
                                    local_110_ = _e9328_;
                                    local_111_ = _e9326_;
                                    local_112_ = _e9324_;
                                    let _e9333_ = (_e9332_ < select(2u, 1u, _e134_));
                                    if _e9333_ {
                                        phi_20587_ = _e9322_;
                                        phi_303_ = _e9324_;
                                        phi_306_ = _e9326_;
                                        phi_308_ = _e9328_;
                                        phi_310_ = _e9330_;
                                        phi_312_ = 0u;
                                        loop {
                                            let _e9335_ = phi_20587_;
                                            let _e9337_ = phi_303_;
                                            let _e9339_ = phi_306_;
                                            let _e9341_ = phi_308_;
                                            let _e9343_ = phi_310_;
                                            let _e9345_ = phi_312_;
                                            local_113_ = _e9337_;
                                            local_114_ = _e9339_;
                                            local_115_ = _e9341_;
                                            local_116_ = _e9343_;
                                            let _e9346_ = (_e9345_ < 4u);
                                            if _e9346_ {
                                                local[0] = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                local[1] = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                local[2] = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                local[3] = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                phi_354_ = 0u;
                                                loop {
                                                    let _e9352_ = phi_354_;
                                                    let _e9353_ = (_e9352_ < 4u);
                                                    if _e9353_ {
                                                        let _e9355_ = ((_e108_ * 4u) + _e9352_);
                                                        if (_e9355_ < _e122_) {
                                                            let _e9365_ = (((_e129_ * 8u) + (((_e128_ * _e122_) + _e9355_) * 16u)) + (((_e9332_ * 4u) + _e9345_) * 2u));
                                                            let _e9366_ = (_e9365_ < _e106_);
                                                            if _e9366_ {
                                                                if _e9366_ {
                                                                } else {
                                                                    phi_20581_ = true;
                                                                    break;
                                                                }
                                                                let _e9369_ = tile_adj_boundaries.member[_e9365_];
                                                                phi_389_ = _e9369_;
                                                            } else {
                                                                phi_389_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e9371_ = phi_389_;
                                                            let _e9372_ = (_e9365_ + 1u);
                                                            let _e9373_ = (_e9372_ < _e106_);
                                                            if _e9373_ {
                                                                if _e9373_ {
                                                                } else {
                                                                    phi_20581_ = true;
                                                                    break;
                                                                }
                                                                let _e9376_ = tile_adj_boundaries.member[_e9372_];
                                                                phi_402_ = _e9376_;
                                                            } else {
                                                                phi_402_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e9378_ = phi_402_;
                                                            if _e9353_ {
                                                            } else {
                                                                phi_20581_ = true;
                                                                break;
                                                            }
                                                            local[_e9352_] = type_24_(_e9371_.x, _e9371_.y, _e9371_.z, _e9371_.w, _e9378_.x, _e9378_.y);
                                                        }
                                                        phi_355_ = (_e9352_ + 1u);
                                                    } else {
                                                        phi_355_ = u32();
                                                    }
                                                    let _e9389_ = phi_355_;
                                                    phi_354_ = _e9389_;
                                                    phi_20581_ = _e9335_;
                                                    if !(_e9353_) {
                                                        break;
                                                    }
                                                }
                                                let _e9392_ = phi_20581_;
                                                phi_20625_ = _e9392_;
                                                if _e9392_ {
                                                    break;
                                                }
                                                let _e9393_ = local[2];
                                                let _e9400_ = local[3];
                                                let _e9409_ = ((_e9393_.member * _e9400_.member) + (_e9393_.member_1_ * _e9400_.member_2_));
                                                let _e9412_ = ((_e9393_.member * _e9400_.member_1_) + (_e9393_.member_1_ * _e9400_.member_3_));
                                                let _e9415_ = ((_e9393_.member_2_ * _e9400_.member) + (_e9393_.member_3_ * _e9400_.member_2_));
                                                let _e9418_ = ((_e9393_.member_2_ * _e9400_.member_1_) + (_e9393_.member_3_ * _e9400_.member_3_));
                                                let _e9422_ = (((_e9393_.member * _e9400_.member_4_) + (_e9393_.member_1_ * _e9400_.member_5_)) + _e9393_.member_4_);
                                                let _e9426_ = (((_e9393_.member_2_ * _e9400_.member_4_) + (_e9393_.member_3_ * _e9400_.member_5_)) + _e9393_.member_5_);
                                                let _e9427_ = local[1];
                                                let _e9436_ = ((_e9427_.member * _e9409_) + (_e9427_.member_1_ * _e9415_));
                                                let _e9439_ = ((_e9427_.member * _e9412_) + (_e9427_.member_1_ * _e9418_));
                                                let _e9442_ = ((_e9427_.member_2_ * _e9409_) + (_e9427_.member_3_ * _e9415_));
                                                let _e9445_ = ((_e9427_.member_2_ * _e9412_) + (_e9427_.member_3_ * _e9418_));
                                                let _e9449_ = (((_e9427_.member * _e9422_) + (_e9427_.member_1_ * _e9426_)) + _e9427_.member_4_);
                                                let _e9453_ = (((_e9427_.member_2_ * _e9422_) + (_e9427_.member_3_ * _e9426_)) + _e9427_.member_5_);
                                                let _e9454_ = local[0];
                                                let _e9463_ = ((_e9454_.member * _e9436_) + (_e9454_.member_1_ * _e9442_));
                                                let _e9466_ = ((_e9454_.member * _e9439_) + (_e9454_.member_1_ * _e9445_));
                                                let _e9469_ = ((_e9454_.member_2_ * _e9436_) + (_e9454_.member_3_ * _e9442_));
                                                let _e9472_ = ((_e9454_.member_2_ * _e9439_) + (_e9454_.member_3_ * _e9445_));
                                                let _e9476_ = (((_e9454_.member * _e9449_) + (_e9454_.member_1_ * _e9453_)) + _e9454_.member_4_);
                                                let _e9480_ = (((_e9454_.member_2_ * _e9449_) + (_e9454_.member_3_ * _e9453_)) + _e9454_.member_5_);
                                                let _e9481_ = (_e9332_ == 0u);
                                                if _e9481_ {
                                                    let _e9498_ = (_e9345_ & 3u);
                                                    switch bitcast<i32>(_e9498_) {
                                                        case 0: {
                                                            phi_588_ = _e9270_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_588_ = _e9270_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_588_ = _e9270_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_588_ = _e9270_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9505_ = phi_588_;
                                                    switch bitcast<i32>(_e9498_) {
                                                        case 0: {
                                                            phi_599_ = _e9277_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_599_ = _e9277_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_599_ = _e9277_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_599_ = _e9277_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9512_ = phi_599_;
                                                    phi_624_ = array<f32, 2>(_e9505_, _e9512_);
                                                } else {
                                                    let _e9482_ = (_e9345_ & 3u);
                                                    switch bitcast<i32>(_e9482_) {
                                                        case 0: {
                                                            phi_611_ = _e9284_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_611_ = _e9284_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_611_ = _e9284_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_611_ = _e9284_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9489_ = phi_611_;
                                                    switch bitcast<i32>(_e9482_) {
                                                        case 0: {
                                                            phi_622_ = _e9291_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_622_ = _e9291_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_622_ = _e9291_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_622_ = _e9291_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9496_ = phi_622_;
                                                    phi_624_ = array<f32, 2>(_e9489_, _e9496_);
                                                }
                                                let _e9515_ = phi_624_;
                                                let _e9516_ = (_e108_ & 255u);
                                                let _e9518_ = (_e9516_ >> bitcast<u32>(1i));
                                                let _e9520_ = ((_e9516_ & 1u) != 0u);
                                                if _e9520_ {
                                                    let _e9521_ = (_e9518_ & 127u);
                                                    if (_e9521_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9521_] = _e9463_;
                                                    let _e9524_ = (128u + _e9521_);
                                                    if (_e9524_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9524_] = _e9466_;
                                                    let _e9527_ = (256u + _e9521_);
                                                    if (_e9527_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9527_] = _e9469_;
                                                    let _e9530_ = (384u + _e9521_);
                                                    if (_e9530_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9530_] = _e9472_;
                                                    let _e9533_ = (512u + _e9521_);
                                                    if (_e9533_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9533_] = _e9476_;
                                                    let _e9536_ = (640u + _e9521_);
                                                    if (_e9536_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9536_] = _e9480_;
                                                }
                                                workgroupBarrier();
                                                if _e9520_ {
                                                    phi_749_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    phi_750_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                } else {
                                                    let _e9539_ = (_e9518_ & 127u);
                                                    if (_e9539_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9542_ = scan_scratch[_e9539_];
                                                    let _e9543_ = (128u + _e9539_);
                                                    if (_e9543_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9546_ = scan_scratch[_e9543_];
                                                    let _e9547_ = (256u + _e9539_);
                                                    if (_e9547_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9550_ = scan_scratch[_e9547_];
                                                    let _e9551_ = (384u + _e9539_);
                                                    if (_e9551_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9554_ = scan_scratch[_e9551_];
                                                    let _e9555_ = (512u + _e9539_);
                                                    if (_e9555_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9558_ = scan_scratch[_e9555_];
                                                    let _e9559_ = (640u + _e9539_);
                                                    if (_e9559_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9562_ = scan_scratch[_e9559_];
                                                    phi_749_ = type_24_(((_e9463_ * _e9542_) + (_e9466_ * _e9550_)), ((_e9463_ * _e9546_) + (_e9466_ * _e9554_)), ((_e9469_ * _e9542_) + (_e9472_ * _e9550_)), ((_e9469_ * _e9546_) + (_e9472_ * _e9554_)), (((_e9463_ * _e9558_) + (_e9466_ * _e9562_)) + _e9476_), (((_e9469_ * _e9558_) + (_e9472_ * _e9562_)) + _e9480_));
                                                    phi_750_ = type_24_(_e9542_, _e9546_, _e9550_, _e9554_, _e9558_, _e9562_);
                                                }
                                                let _e9586_ = phi_749_;
                                                let _e9588_ = phi_750_;
                                                workgroupBarrier();
                                                if _e9520_ {
                                                } else {
                                                    let _e9589_ = (_e9518_ & 127u);
                                                    if (_e9589_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9589_] = _e9586_.member;
                                                    let _e9594_ = (128u + _e9589_);
                                                    if (_e9594_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9594_] = _e9586_.member_1_;
                                                    let _e9598_ = (256u + _e9589_);
                                                    if (_e9598_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9598_] = _e9586_.member_2_;
                                                    let _e9602_ = (384u + _e9589_);
                                                    if (_e9602_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9602_] = _e9586_.member_3_;
                                                    let _e9606_ = (512u + _e9589_);
                                                    if (_e9606_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9606_] = _e9586_.member_4_;
                                                    let _e9610_ = (640u + _e9589_);
                                                    if (_e9610_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9610_] = _e9586_.member_5_;
                                                }
                                                workgroupBarrier();
                                                let _e9613_ = (_e9516_ < 128u);
                                                if _e9613_ {
                                                    let _e9614_ = (_e9516_ & 127u);
                                                    if (_e9614_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9617_ = scan_scratch[_e9614_];
                                                    let _e9618_ = (128u + _e9614_);
                                                    if (_e9618_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9621_ = scan_scratch[_e9618_];
                                                    let _e9622_ = (256u + _e9614_);
                                                    if (_e9622_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9625_ = scan_scratch[_e9622_];
                                                    let _e9626_ = (384u + _e9614_);
                                                    if (_e9626_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9629_ = scan_scratch[_e9626_];
                                                    let _e9630_ = (512u + _e9614_);
                                                    if (_e9630_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9633_ = scan_scratch[_e9630_];
                                                    let _e9634_ = (640u + _e9614_);
                                                    if (_e9634_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9637_ = scan_scratch[_e9634_];
                                                    phi_856_ = type_24_(_e9617_, _e9621_, _e9625_, _e9629_, _e9633_, _e9637_);
                                                } else {
                                                    phi_856_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e9640_ = phi_856_;
                                                phi_858_ = 1u;
                                                phi_861_ = _e9640_;
                                                loop {
                                                    let _e9642_ = phi_858_;
                                                    let _e9644_ = phi_861_;
                                                    let _e9645_ = (_e9642_ < 128u);
                                                    if _e9645_ {
                                                        if _e9613_ {
                                                            let _e9646_ = (_e9516_ + _e9642_);
                                                            let _e9647_ = (_e9646_ < 128u);
                                                            if _e9647_ {
                                                                let _e9648_ = (_e9646_ & 127u);
                                                                if (_e9648_ < 1024u) {
                                                                } else {
                                                                    phi_20598_ = true;
                                                                    break;
                                                                }
                                                                let _e9651_ = scan_scratch[_e9648_];
                                                                let _e9652_ = (128u + _e9648_);
                                                                if (_e9652_ < 1024u) {
                                                                } else {
                                                                    phi_20598_ = true;
                                                                    break;
                                                                }
                                                                let _e9655_ = scan_scratch[_e9652_];
                                                                let _e9656_ = (256u + _e9648_);
                                                                if (_e9656_ < 1024u) {
                                                                } else {
                                                                    phi_20598_ = true;
                                                                    break;
                                                                }
                                                                let _e9659_ = scan_scratch[_e9656_];
                                                                let _e9660_ = (384u + _e9648_);
                                                                if (_e9660_ < 1024u) {
                                                                } else {
                                                                    phi_20598_ = true;
                                                                    break;
                                                                }
                                                                let _e9663_ = scan_scratch[_e9660_];
                                                                let _e9664_ = (512u + _e9648_);
                                                                if (_e9664_ < 1024u) {
                                                                } else {
                                                                    phi_20598_ = true;
                                                                    break;
                                                                }
                                                                let _e9667_ = scan_scratch[_e9664_];
                                                                let _e9668_ = (640u + _e9648_);
                                                                if (_e9668_ < 1024u) {
                                                                } else {
                                                                    phi_20598_ = true;
                                                                    break;
                                                                }
                                                                let _e9671_ = scan_scratch[_e9668_];
                                                                phi_962_ = type_24_(((_e9644_.member * _e9651_) + (_e9644_.member_1_ * _e9659_)), ((_e9644_.member * _e9655_) + (_e9644_.member_1_ * _e9663_)), ((_e9644_.member_2_ * _e9651_) + (_e9644_.member_3_ * _e9659_)), ((_e9644_.member_2_ * _e9655_) + (_e9644_.member_3_ * _e9663_)), (((_e9644_.member * _e9667_) + (_e9644_.member_1_ * _e9671_)) + _e9644_.member_4_), (((_e9644_.member_2_ * _e9667_) + (_e9644_.member_3_ * _e9671_)) + _e9644_.member_5_));
                                                            } else {
                                                                phi_962_ = type_24_();
                                                            }
                                                            let _e9700_ = phi_962_;
                                                            phi_964_ = _e9700_;
                                                            phi_965_ = select(true, false, _e9647_);
                                                        } else {
                                                            phi_964_ = type_24_();
                                                            phi_965_ = true;
                                                        }
                                                        let _e9703_ = phi_964_;
                                                        let _e9705_ = phi_965_;
                                                        if _e9705_ {
                                                            phi_969_ = _e9644_;
                                                        } else {
                                                            phi_969_ = _e9703_;
                                                        }
                                                        let _e9707_ = phi_969_;
                                                        workgroupBarrier();
                                                        if _e9613_ {
                                                            let _e9708_ = (_e9516_ & 127u);
                                                            if (_e9708_ < 1024u) {
                                                            } else {
                                                                phi_20598_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9708_] = _e9707_.member;
                                                            let _e9713_ = (128u + _e9708_);
                                                            if (_e9713_ < 1024u) {
                                                            } else {
                                                                phi_20598_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9713_] = _e9707_.member_1_;
                                                            let _e9717_ = (256u + _e9708_);
                                                            if (_e9717_ < 1024u) {
                                                            } else {
                                                                phi_20598_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9717_] = _e9707_.member_2_;
                                                            let _e9721_ = (384u + _e9708_);
                                                            if (_e9721_ < 1024u) {
                                                            } else {
                                                                phi_20598_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9721_] = _e9707_.member_3_;
                                                            let _e9725_ = (512u + _e9708_);
                                                            if (_e9725_ < 1024u) {
                                                            } else {
                                                                phi_20598_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9725_] = _e9707_.member_4_;
                                                            let _e9729_ = (640u + _e9708_);
                                                            if (_e9729_ < 1024u) {
                                                            } else {
                                                                phi_20598_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9729_] = _e9707_.member_5_;
                                                            phi_1022_ = _e9707_;
                                                        } else {
                                                            phi_1022_ = _e9644_;
                                                        }
                                                        let _e9733_ = phi_1022_;
                                                        workgroupBarrier();
                                                        phi_859_ = (_e9642_ << bitcast<u32>(1i));
                                                        phi_862_ = _e9733_;
                                                    } else {
                                                        phi_859_ = u32();
                                                        phi_862_ = type_24_();
                                                    }
                                                    let _e9737_ = phi_859_;
                                                    let _e9739_ = phi_862_;
                                                    phi_858_ = _e9737_;
                                                    phi_861_ = _e9739_;
                                                    phi_20598_ = _e9392_;
                                                    if !(_e9645_) {
                                                        break;
                                                    }
                                                }
                                                let _e9742_ = phi_20598_;
                                                phi_20625_ = _e9742_;
                                                if _e9742_ {
                                                    break;
                                                }
                                                let _e9743_ = (_e9518_ + 1u);
                                                if (_e9743_ < 128u) {
                                                    let _e9745_ = (_e9743_ & 127u);
                                                    if (_e9745_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9748_ = scan_scratch[_e9745_];
                                                    let _e9749_ = (128u + _e9745_);
                                                    if (_e9749_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9752_ = scan_scratch[_e9749_];
                                                    let _e9753_ = (256u + _e9745_);
                                                    if (_e9753_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9756_ = scan_scratch[_e9753_];
                                                    let _e9757_ = (384u + _e9745_);
                                                    if (_e9757_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9760_ = scan_scratch[_e9757_];
                                                    let _e9761_ = (512u + _e9745_);
                                                    if (_e9761_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9764_ = scan_scratch[_e9761_];
                                                    let _e9765_ = (640u + _e9745_);
                                                    if (_e9765_ < 1024u) {
                                                    } else {
                                                        phi_20625_ = true;
                                                        break;
                                                    }
                                                    let _e9768_ = scan_scratch[_e9765_];
                                                    phi_1080_ = type_24_(_e9748_, _e9752_, _e9756_, _e9760_, _e9764_, _e9768_);
                                                } else {
                                                    phi_1080_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e9771_ = phi_1080_;
                                                if _e9520_ {
                                                    phi_1131_ = _e9771_;
                                                } else {
                                                    phi_1131_ = type_24_(((_e9588_.member * _e9771_.member) + (_e9588_.member_1_ * _e9771_.member_2_)), ((_e9588_.member * _e9771_.member_1_) + (_e9588_.member_1_ * _e9771_.member_3_)), ((_e9588_.member_2_ * _e9771_.member) + (_e9588_.member_3_ * _e9771_.member_2_)), ((_e9588_.member_2_ * _e9771_.member_1_) + (_e9588_.member_3_ * _e9771_.member_3_)), (((_e9588_.member * _e9771_.member_4_) + (_e9588_.member_1_ * _e9771_.member_5_)) + _e9588_.member_4_), (((_e9588_.member_2_ * _e9771_.member_4_) + (_e9588_.member_3_ * _e9771_.member_5_)) + _e9588_.member_5_));
                                                }
                                                let _e9806_ = phi_1131_;
                                                let _e9808_ = scan_scratch[0];
                                                let _e9810_ = scan_scratch[128];
                                                let _e9812_ = scan_scratch[256];
                                                let _e9814_ = scan_scratch[384];
                                                let _e9816_ = scan_scratch[512];
                                                let _e9818_ = scan_scratch[640];
                                                workgroupBarrier();
                                                let _e9827_ = (((_e9806_.member * _e9515_[0]) + (_e9806_.member_1_ * _e9515_[1])) + _e9806_.member_4_);
                                                let _e9834_ = (((_e9806_.member_2_ * _e9515_[0]) + (_e9806_.member_3_ * _e9515_[1])) + _e9806_.member_5_);
                                                let _e9835_ = local[3];
                                                let _e9845_ = (((_e9835_.member * _e9827_) + (_e9835_.member_1_ * _e9834_)) + _e9835_.member_4_);
                                                let _e9849_ = (((_e9835_.member_2_ * _e9827_) + (_e9835_.member_3_ * _e9834_)) + _e9835_.member_5_);
                                                let _e9850_ = local[2];
                                                let _e9860_ = (((_e9850_.member * _e9845_) + (_e9850_.member_1_ * _e9849_)) + _e9850_.member_4_);
                                                let _e9864_ = (((_e9850_.member_2_ * _e9845_) + (_e9850_.member_3_ * _e9849_)) + _e9850_.member_5_);
                                                let _e9865_ = local[1];
                                                local_1_[0] = array<f32, 2>((((_e9865_.member * _e9860_) + (_e9865_.member_1_ * _e9864_)) + _e9865_.member_4_), (((_e9865_.member_2_ * _e9860_) + (_e9865_.member_3_ * _e9864_)) + _e9865_.member_5_));
                                                local_1_[1] = array<f32, 2>(_e9860_, _e9864_);
                                                local_1_[2] = array<f32, 2>(_e9845_, _e9849_);
                                                local_1_[3] = array<f32, 2>(_e9827_, _e9834_);
                                                workgroupBarrier();
                                                phi_1288_ = 0u;
                                                loop {
                                                    let _e9889_ = phi_1288_;
                                                    let _e9890_ = (_e9889_ < 4u);
                                                    if _e9890_ {
                                                        let _e9892_ = ((_e108_ * 4u) + _e9889_);
                                                        if (_e9892_ < _e122_) {
                                                            let _e9903_ = ((((_e129_ * 8u) + (((_e128_ * _e122_) + _e9892_) * 16u)) + (((_e9332_ * 4u) + _e9345_) * 2u)) + 1u);
                                                            if _e9890_ {
                                                            } else {
                                                                phi_20614_ = true;
                                                                break;
                                                            }
                                                            let _e9906_ = local[_e9889_].member_4_;
                                                            if _e9890_ {
                                                            } else {
                                                                phi_20614_ = true;
                                                                break;
                                                            }
                                                            let _e9909_ = local[_e9889_].member_5_;
                                                            if _e9890_ {
                                                            } else {
                                                                phi_20614_ = true;
                                                                break;
                                                            }
                                                            let _e9912_ = local_1_[_e9889_][0];
                                                            let _e9913_ = bitcast<u32>(_e9912_);
                                                            let _e9914_ = (_e9913_ & 2139095040u);
                                                            if (_e9914_ == 2139095040u) {
                                                                phi_1347_ = true;
                                                            } else {
                                                                phi_1347_ = (_e9914_ == 0u);
                                                            }
                                                            let _e9918_ = phi_1347_;
                                                            if _e9890_ {
                                                            } else {
                                                                phi_20614_ = true;
                                                                break;
                                                            }
                                                            let _e9923_ = local_1_[_e9889_][1];
                                                            let _e9924_ = bitcast<u32>(_e9923_);
                                                            let _e9925_ = (_e9924_ & 2139095040u);
                                                            if (_e9925_ == 2139095040u) {
                                                                phi_1371_ = true;
                                                            } else {
                                                                phi_1371_ = (_e9925_ == 0u);
                                                            }
                                                            let _e9929_ = phi_1371_;
                                                            let _e9933_ = (_e9903_ < _e106_);
                                                            if _e9933_ {
                                                                if _e9933_ {
                                                                } else {
                                                                    phi_20614_ = true;
                                                                    break;
                                                                }
                                                                tile_adj_boundaries.member[_e9903_] = vec4<f32>(_e9906_, _e9909_, bitcast<f32>(select(_e9913_, 0u, _e9918_)), bitcast<f32>(select(_e9924_, 0u, _e9929_)));
                                                            }
                                                        }
                                                        phi_1289_ = (_e9889_ + 1u);
                                                    } else {
                                                        phi_1289_ = u32();
                                                    }
                                                    let _e9938_ = phi_1289_;
                                                    phi_1288_ = _e9938_;
                                                    phi_20614_ = _e9742_;
                                                    if !(_e9890_) {
                                                        break;
                                                    }
                                                }
                                                let _e9941_ = phi_20614_;
                                                phi_20625_ = _e9941_;
                                                if _e9941_ {
                                                    break;
                                                }
                                                if (_e108_ == 0u) {
                                                    let _e9946_ = (((_e9808_ * _e9515_[0]) + (_e9810_ * _e9515_[1])) + _e9816_);
                                                    let _e9950_ = (((_e9812_ * _e9515_[0]) + (_e9814_ * _e9515_[1])) + _e9818_);
                                                    if _e9481_ {
                                                        let _e10014_ = bitcast<u32>(_e9946_);
                                                        let _e10015_ = (_e10014_ & 2139095040u);
                                                        if (_e10015_ == 2139095040u) {
                                                            phi_1419_ = true;
                                                        } else {
                                                            phi_1419_ = (_e10015_ == 0u);
                                                        }
                                                        let _e10019_ = phi_1419_;
                                                        let _e10021_ = bitcast<f32>(select(_e10014_, 0u, _e10019_));
                                                        let _e10022_ = (_e9345_ & 3u);
                                                        switch bitcast<i32>(_e10022_) {
                                                            case 0: {
                                                                phi_1435_ = vec4<f32>(_e10021_, _e9343_.y, _e9343_.z, _e9343_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1435_ = vec4<f32>(_e9343_.x, _e10021_, _e9343_.z, _e9343_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1435_ = vec4<f32>(_e9343_.x, _e9343_.y, _e10021_, _e9343_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1435_ = vec4<f32>(_e9343_.x, _e9343_.y, _e9343_.z, _e10021_);
                                                                break;
                                                            }
                                                        }
                                                        let _e10045_ = phi_1435_;
                                                        let _e10046_ = bitcast<u32>(_e9950_);
                                                        let _e10047_ = (_e10046_ & 2139095040u);
                                                        if (_e10047_ == 2139095040u) {
                                                            phi_1446_ = true;
                                                        } else {
                                                            phi_1446_ = (_e10047_ == 0u);
                                                        }
                                                        let _e10051_ = phi_1446_;
                                                        let _e10053_ = bitcast<f32>(select(_e10046_, 0u, _e10051_));
                                                        switch bitcast<i32>(_e10022_) {
                                                            case 0: {
                                                                phi_1462_ = vec4<f32>(_e10053_, _e9341_.y, _e9341_.z, _e9341_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1462_ = vec4<f32>(_e9341_.x, _e10053_, _e9341_.z, _e9341_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1462_ = vec4<f32>(_e9341_.x, _e9341_.y, _e10053_, _e9341_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1462_ = vec4<f32>(_e9341_.x, _e9341_.y, _e9341_.z, _e10053_);
                                                                break;
                                                            }
                                                        }
                                                        let _e10076_ = phi_1462_;
                                                        phi_1517_ = _e9337_;
                                                        phi_1518_ = _e9339_;
                                                        phi_1519_ = _e10076_;
                                                        phi_1520_ = _e10045_;
                                                    } else {
                                                        let _e9951_ = bitcast<u32>(_e9946_);
                                                        let _e9952_ = (_e9951_ & 2139095040u);
                                                        if (_e9952_ == 2139095040u) {
                                                            phi_1473_ = true;
                                                        } else {
                                                            phi_1473_ = (_e9952_ == 0u);
                                                        }
                                                        let _e9956_ = phi_1473_;
                                                        let _e9958_ = bitcast<f32>(select(_e9951_, 0u, _e9956_));
                                                        let _e9959_ = (_e9345_ & 3u);
                                                        switch bitcast<i32>(_e9959_) {
                                                            case 0: {
                                                                phi_1489_ = vec4<f32>(_e9958_, _e9339_.y, _e9339_.z, _e9339_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1489_ = vec4<f32>(_e9339_.x, _e9958_, _e9339_.z, _e9339_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1489_ = vec4<f32>(_e9339_.x, _e9339_.y, _e9958_, _e9339_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1489_ = vec4<f32>(_e9339_.x, _e9339_.y, _e9339_.z, _e9958_);
                                                                break;
                                                            }
                                                        }
                                                        let _e9982_ = phi_1489_;
                                                        let _e9983_ = bitcast<u32>(_e9950_);
                                                        let _e9984_ = (_e9983_ & 2139095040u);
                                                        if (_e9984_ == 2139095040u) {
                                                            phi_1500_ = true;
                                                        } else {
                                                            phi_1500_ = (_e9984_ == 0u);
                                                        }
                                                        let _e9988_ = phi_1500_;
                                                        let _e9990_ = bitcast<f32>(select(_e9983_, 0u, _e9988_));
                                                        switch bitcast<i32>(_e9959_) {
                                                            case 0: {
                                                                phi_1516_ = vec4<f32>(_e9990_, _e9337_.y, _e9337_.z, _e9337_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1516_ = vec4<f32>(_e9337_.x, _e9990_, _e9337_.z, _e9337_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1516_ = vec4<f32>(_e9337_.x, _e9337_.y, _e9990_, _e9337_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1516_ = vec4<f32>(_e9337_.x, _e9337_.y, _e9337_.z, _e9990_);
                                                                break;
                                                            }
                                                        }
                                                        let _e10013_ = phi_1516_;
                                                        phi_1517_ = _e10013_;
                                                        phi_1518_ = _e9982_;
                                                        phi_1519_ = _e9341_;
                                                        phi_1520_ = _e9343_;
                                                    }
                                                    let _e10078_ = phi_1517_;
                                                    let _e10080_ = phi_1518_;
                                                    let _e10082_ = phi_1519_;
                                                    let _e10084_ = phi_1520_;
                                                    phi_1521_ = _e10078_;
                                                    phi_1522_ = _e10080_;
                                                    phi_1523_ = _e10082_;
                                                    phi_1524_ = _e10084_;
                                                } else {
                                                    phi_1521_ = _e9337_;
                                                    phi_1522_ = _e9339_;
                                                    phi_1523_ = _e9341_;
                                                    phi_1524_ = _e9343_;
                                                }
                                                let _e10086_ = phi_1521_;
                                                let _e10088_ = phi_1522_;
                                                let _e10090_ = phi_1523_;
                                                let _e10092_ = phi_1524_;
                                                phi_20626_ = _e9941_;
                                                phi_304_ = _e10086_;
                                                phi_307_ = _e10088_;
                                                phi_309_ = _e10090_;
                                                phi_311_ = _e10092_;
                                                phi_313_ = (_e9345_ + 1u);
                                            } else {
                                                phi_20626_ = _e9335_;
                                                phi_304_ = vec4<f32>();
                                                phi_307_ = vec4<f32>();
                                                phi_309_ = vec4<f32>();
                                                phi_311_ = vec4<f32>();
                                                phi_313_ = u32();
                                            }
                                            let _e10095_ = phi_20626_;
                                            let _e10097_ = phi_304_;
                                            let _e10099_ = phi_307_;
                                            let _e10101_ = phi_309_;
                                            let _e10103_ = phi_311_;
                                            let _e10105_ = phi_313_;
                                            phi_20587_ = _e10095_;
                                            phi_303_ = _e10097_;
                                            phi_306_ = _e10099_;
                                            phi_308_ = _e10101_;
                                            phi_310_ = _e10103_;
                                            phi_312_ = _e10105_;
                                            phi_20625_ = _e10095_;
                                            if !(_e9346_) {
                                                break;
                                            }
                                        }
                                        let _e10108_ = phi_20625_;
                                        phi_20641_ = _e10108_;
                                        if _e10108_ {
                                            break;
                                        }
                                        phi_20642_ = _e10108_;
                                        let _e11328_ = local_113_;
                                        phi_286_ = _e11328_;
                                        let _e11331_ = local_114_;
                                        phi_289_ = _e11331_;
                                        let _e11334_ = local_115_;
                                        phi_291_ = _e11334_;
                                        let _e11337_ = local_116_;
                                        phi_293_ = _e11337_;
                                        phi_295_ = (_e9332_ + 1u);
                                    } else {
                                        phi_20642_ = _e9322_;
                                        phi_286_ = vec4<f32>();
                                        phi_289_ = vec4<f32>();
                                        phi_291_ = vec4<f32>();
                                        phi_293_ = vec4<f32>();
                                        phi_295_ = u32();
                                    }
                                    let _e10111_ = phi_20642_;
                                    let _e10113_ = phi_286_;
                                    let _e10115_ = phi_289_;
                                    let _e10117_ = phi_291_;
                                    let _e10119_ = phi_293_;
                                    let _e10121_ = phi_295_;
                                    phi_20588_ = _e10111_;
                                    phi_285_ = _e10113_;
                                    phi_288_ = _e10115_;
                                    phi_290_ = _e10117_;
                                    phi_292_ = _e10119_;
                                    phi_294_ = _e10121_;
                                    phi_20641_ = _e10111_;
                                    if !(_e9333_) {
                                        break;
                                    }
                                }
                                let _e10124_ = phi_20641_;
                                if _e10124_ {
                                    break;
                                }
                                if (_e108_ == 0u) {
                                    if _e9293_ {
                                        if _e9293_ {
                                        } else {
                                            break;
                                        }
                                        let _e10129_ = local_109_;
                                        tile_adj_boundaries.member[_e9292_] = _e10129_;
                                    }
                                    if _e9300_ {
                                        if _e9300_ {
                                        } else {
                                            break;
                                        }
                                        let _e10133_ = local_110_;
                                        tile_adj_boundaries.member[_e9299_] = _e10133_;
                                    }
                                    if _e134_ {
                                    } else {
                                        if _e9307_ {
                                            if _e9307_ {
                                            } else {
                                                break;
                                            }
                                            let _e10137_ = local_111_;
                                            tile_adj_boundaries.member[_e9306_] = _e10137_;
                                        }
                                        if _e9314_ {
                                            if _e9314_ {
                                            } else {
                                                break;
                                            }
                                            let _e10141_ = local_112_;
                                            tile_adj_boundaries.member[_e9313_] = _e10141_;
                                        }
                                    }
                                }
                            } else {
                                let _e141_ = uniforms.member.member_4_;
                                let _e143_ = (_e141_ + _e89_.x);
                                if (_e143_ >= _e122_) {
                                } else {
                                    let _e145_ = (_e128_ * 20u);
                                    let _e146_ = (_e145_ < _e96_);
                                    if _e146_ {
                                        if _e146_ {
                                        } else {
                                            break;
                                        }
                                        let _e149_ = stage_params.member[_e145_];
                                        phi_1599_ = _e149_;
                                    } else {
                                        phi_1599_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e151_ = phi_1599_;
                                    let _e152_ = (_e145_ + 1u);
                                    let _e153_ = (_e152_ < _e96_);
                                    if _e153_ {
                                        if _e153_ {
                                        } else {
                                            break;
                                        }
                                        let _e156_ = stage_params.member[_e152_];
                                        phi_1612_ = _e156_;
                                    } else {
                                        phi_1612_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e158_ = phi_1612_;
                                    let _e159_ = (_e145_ + 2u);
                                    let _e160_ = (_e159_ < _e96_);
                                    if _e160_ {
                                        if _e160_ {
                                        } else {
                                            break;
                                        }
                                        let _e163_ = stage_params.member[_e159_];
                                        phi_1625_ = _e163_;
                                    } else {
                                        phi_1625_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e165_ = phi_1625_;
                                    let _e166_ = (_e145_ + 3u);
                                    let _e167_ = (_e166_ < _e96_);
                                    if _e167_ {
                                        if _e167_ {
                                        } else {
                                            break;
                                        }
                                        let _e170_ = stage_params.member[_e166_];
                                        phi_1638_ = _e170_;
                                    } else {
                                        phi_1638_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e172_ = phi_1638_;
                                    let _e173_ = (_e145_ + 4u);
                                    let _e174_ = (_e173_ < _e96_);
                                    if _e174_ {
                                        if _e174_ {
                                        } else {
                                            break;
                                        }
                                        let _e177_ = stage_params.member[_e173_];
                                        phi_1651_ = _e177_;
                                    } else {
                                        phi_1651_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e179_ = phi_1651_;
                                    let _e180_ = (_e145_ + 5u);
                                    let _e181_ = (_e180_ < _e96_);
                                    if _e181_ {
                                        if _e181_ {
                                        } else {
                                            break;
                                        }
                                        let _e184_ = stage_params.member[_e180_];
                                        phi_1664_ = _e184_;
                                    } else {
                                        phi_1664_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e186_ = phi_1664_;
                                    let _e187_ = (_e145_ + 6u);
                                    let _e188_ = (_e187_ < _e96_);
                                    if _e188_ {
                                        if _e188_ {
                                        } else {
                                            break;
                                        }
                                        let _e191_ = stage_params.member[_e187_];
                                        phi_1677_ = _e191_;
                                    } else {
                                        phi_1677_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e193_ = phi_1677_;
                                    let _e194_ = (_e145_ + 7u);
                                    let _e195_ = (_e194_ < _e96_);
                                    if _e195_ {
                                        if _e195_ {
                                        } else {
                                            break;
                                        }
                                        let _e198_ = stage_params.member[_e194_];
                                        phi_1690_ = _e198_;
                                    } else {
                                        phi_1690_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e200_ = phi_1690_;
                                    let _e201_ = (_e145_ + 8u);
                                    let _e202_ = (_e201_ < _e96_);
                                    if _e202_ {
                                        if _e202_ {
                                        } else {
                                            break;
                                        }
                                        let _e205_ = stage_params.member[_e201_];
                                        phi_1703_ = _e205_;
                                    } else {
                                        phi_1703_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e207_ = phi_1703_;
                                    let _e208_ = (_e145_ + 9u);
                                    let _e209_ = (_e208_ < _e96_);
                                    if _e209_ {
                                        if _e209_ {
                                        } else {
                                            break;
                                        }
                                        let _e212_ = stage_params.member[_e208_];
                                        phi_1716_ = _e212_;
                                    } else {
                                        phi_1716_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e214_ = phi_1716_;
                                    let _e215_ = (_e145_ + 10u);
                                    let _e216_ = (_e215_ < _e96_);
                                    if _e216_ {
                                        if _e216_ {
                                        } else {
                                            break;
                                        }
                                        let _e219_ = stage_params.member[_e215_];
                                        phi_1729_ = _e219_;
                                    } else {
                                        phi_1729_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e221_ = phi_1729_;
                                    let _e222_ = (_e145_ + 11u);
                                    let _e223_ = (_e222_ < _e96_);
                                    if _e223_ {
                                        if _e223_ {
                                        } else {
                                            break;
                                        }
                                        let _e226_ = stage_params.member[_e222_];
                                        phi_1742_ = _e226_;
                                    } else {
                                        phi_1742_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e228_ = phi_1742_;
                                    let _e229_ = (_e145_ + 12u);
                                    let _e230_ = (_e229_ < _e96_);
                                    if _e230_ {
                                        if _e230_ {
                                        } else {
                                            break;
                                        }
                                        let _e233_ = stage_params.member[_e229_];
                                        phi_1755_ = _e233_;
                                    } else {
                                        phi_1755_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e235_ = phi_1755_;
                                    let _e237_ = (_e145_ + 13u);
                                    let _e238_ = (_e237_ < _e96_);
                                    if _e238_ {
                                        if _e238_ {
                                        } else {
                                            break;
                                        }
                                        let _e241_ = stage_params.member[_e237_];
                                        phi_1769_ = _e241_;
                                    } else {
                                        phi_1769_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e243_ = phi_1769_;
                                    let _e244_ = (_e145_ + 14u);
                                    let _e245_ = (_e244_ < _e96_);
                                    if _e245_ {
                                        if _e245_ {
                                        } else {
                                            break;
                                        }
                                        let _e248_ = stage_params.member[_e244_];
                                        phi_1782_ = _e248_;
                                    } else {
                                        phi_1782_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e250_ = phi_1782_;
                                    let _e251_ = (_e145_ + 15u);
                                    let _e252_ = (_e251_ < _e96_);
                                    if _e252_ {
                                        if _e252_ {
                                        } else {
                                            break;
                                        }
                                        let _e255_ = stage_params.member[_e251_];
                                        phi_1795_ = _e255_;
                                    } else {
                                        phi_1795_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e257_ = phi_1795_;
                                    let _e258_ = (_e145_ + 16u);
                                    let _e259_ = (_e258_ < _e96_);
                                    if _e259_ {
                                        if _e259_ {
                                        } else {
                                            break;
                                        }
                                        let _e262_ = stage_params.member[_e258_];
                                        phi_1808_ = _e262_;
                                    } else {
                                        phi_1808_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e264_ = phi_1808_;
                                    let _e265_ = (_e145_ + 17u);
                                    let _e266_ = (_e265_ < _e96_);
                                    if _e266_ {
                                        if _e266_ {
                                        } else {
                                            break;
                                        }
                                        let _e269_ = stage_params.member[_e265_];
                                        phi_1821_ = _e269_;
                                    } else {
                                        phi_1821_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e271_ = phi_1821_;
                                    let _e272_ = (_e145_ + 18u);
                                    let _e273_ = (_e272_ < _e96_);
                                    if _e273_ {
                                        if _e273_ {
                                        } else {
                                            break;
                                        }
                                        let _e276_ = stage_params.member[_e272_];
                                        phi_1834_ = _e276_;
                                    } else {
                                        phi_1834_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e278_ = phi_1834_;
                                    let _e282_ = ((_e132_ & 4u) != 0u);
                                    let _e285_ = uniforms.member.member_6_;
                                    let _e286_ = select(2u, 1u, _e134_);
                                    let _e287_ = select(4u, 2u, _e134_);
                                    let _e289_ = (_e143_ * 256u);
                                    let _e290_ = (_e289_ + _e108_);
                                    let _e291_ = (_e290_ < _e119_);
                                    if (_e289_ >= _e119_) {
                                        phi_1884_ = 0u;
                                    } else {
                                        let _e293_ = (_e119_ - _e289_);
                                        phi_1884_ = select(_e293_, 256u, (_e293_ > 256u));
                                    }
                                    let _e297_ = phi_1884_;
                                    let _e299_ = ((_e128_ * _e119_) + _e290_);
                                    let _e300_ = (_e129_ * _e119_);
                                    if _e291_ {
                                        if (_e285_ == 0u) {
                                            let _e394_ = (((_e89_.z * _e119_) + _e290_) * _e286_);
                                            let _e395_ = (_e394_ < _e92_);
                                            if _e395_ {
                                                if _e395_ {
                                                } else {
                                                    break;
                                                }
                                                let _e398_ = inputs.member[_e394_];
                                                phi_1909_ = _e398_;
                                            } else {
                                                phi_1909_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e400_ = phi_1909_;
                                            if _e134_ {
                                                phi_1926_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e401_ = (_e394_ + 1u);
                                                let _e402_ = (_e401_ < _e92_);
                                                if _e402_ {
                                                    if _e402_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e405_ = inputs.member[_e401_];
                                                    phi_1925_ = _e405_;
                                                } else {
                                                    phi_1925_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e407_ = phi_1925_;
                                                phi_1926_ = _e407_;
                                            }
                                            let _e409_ = phi_1926_;
                                            if _e134_ {
                                                let _e616_ = bitcast<u32>(_e400_.x);
                                                let _e617_ = (_e616_ & 2139095040u);
                                                if (_e617_ == 2139095040u) {
                                                    phi_1941_ = true;
                                                } else {
                                                    phi_1941_ = (_e617_ == 0u);
                                                }
                                                let _e621_ = phi_1941_;
                                                let _e623_ = bitcast<f32>(select(_e616_, 0u, _e621_));
                                                let _e625_ = bitcast<u32>(_e400_.y);
                                                let _e626_ = (_e625_ & 2139095040u);
                                                if (_e626_ == 2139095040u) {
                                                    phi_1958_ = true;
                                                } else {
                                                    phi_1958_ = (_e626_ == 0u);
                                                }
                                                let _e630_ = phi_1958_;
                                                let _e632_ = bitcast<f32>(select(_e625_, 0u, _e630_));
                                                let _e634_ = bitcast<u32>(_e400_.z);
                                                let _e635_ = (_e634_ & 2139095040u);
                                                if (_e635_ == 2139095040u) {
                                                    phi_1975_ = true;
                                                } else {
                                                    phi_1975_ = (_e635_ == 0u);
                                                }
                                                let _e639_ = phi_1975_;
                                                let _e641_ = bitcast<f32>(select(_e634_, 0u, _e639_));
                                                let _e674_ = bitcast<u32>((((_e243_.x * _e623_) + (_e257_.x * _e632_)) + (_e271_.x * _e641_)));
                                                let _e675_ = (_e674_ & 2139095040u);
                                                if (_e675_ == 2139095040u) {
                                                    phi_2023_ = true;
                                                } else {
                                                    phi_2023_ = (_e675_ == 0u);
                                                }
                                                let _e679_ = phi_2023_;
                                                let _e682_ = bitcast<u32>((((_e243_.y * _e623_) + (_e257_.y * _e632_)) + (_e271_.y * _e641_)));
                                                let _e683_ = (_e682_ & 2139095040u);
                                                if (_e683_ == 2139095040u) {
                                                    phi_2039_ = true;
                                                } else {
                                                    phi_2039_ = (_e683_ == 0u);
                                                }
                                                let _e687_ = phi_2039_;
                                                let _e690_ = bitcast<u32>((((_e243_.z * _e623_) + (_e257_.z * _e632_)) + (_e271_.z * _e641_)));
                                                let _e691_ = (_e690_ & 2139095040u);
                                                if (_e691_ == 2139095040u) {
                                                    phi_2055_ = true;
                                                } else {
                                                    phi_2055_ = (_e691_ == 0u);
                                                }
                                                let _e695_ = phi_2055_;
                                                let _e698_ = bitcast<u32>((((_e243_.w * _e623_) + (_e257_.w * _e632_)) + (_e271_.w * _e641_)));
                                                let _e699_ = (_e698_ & 2139095040u);
                                                if (_e699_ == 2139095040u) {
                                                    phi_2071_ = true;
                                                } else {
                                                    phi_2071_ = (_e699_ == 0u);
                                                }
                                                let _e703_ = phi_2071_;
                                                let _e706_ = vec4<f32>(bitcast<f32>(select(_e674_, 0u, _e679_)), bitcast<f32>(select(_e682_, 0u, _e687_)), bitcast<f32>(select(_e690_, 0u, _e695_)), bitcast<f32>(select(_e698_, 0u, _e703_)));
                                                phi_2396_ = type_28_(_e706_, _e706_);
                                            } else {
                                                let _e411_ = bitcast<u32>(_e400_.x);
                                                let _e412_ = (_e411_ & 2139095040u);
                                                if (_e412_ == 2139095040u) {
                                                    phi_2090_ = true;
                                                } else {
                                                    phi_2090_ = (_e412_ == 0u);
                                                }
                                                let _e416_ = phi_2090_;
                                                let _e418_ = bitcast<f32>(select(_e411_, 0u, _e416_));
                                                let _e420_ = bitcast<u32>(_e400_.y);
                                                let _e421_ = (_e420_ & 2139095040u);
                                                if (_e421_ == 2139095040u) {
                                                    phi_2107_ = true;
                                                } else {
                                                    phi_2107_ = (_e421_ == 0u);
                                                }
                                                let _e425_ = phi_2107_;
                                                let _e427_ = bitcast<f32>(select(_e420_, 0u, _e425_));
                                                let _e429_ = bitcast<u32>(_e400_.z);
                                                let _e430_ = (_e429_ & 2139095040u);
                                                if (_e430_ == 2139095040u) {
                                                    phi_2124_ = true;
                                                } else {
                                                    phi_2124_ = (_e430_ == 0u);
                                                }
                                                let _e434_ = phi_2124_;
                                                let _e436_ = bitcast<f32>(select(_e429_, 0u, _e434_));
                                                let _e438_ = bitcast<u32>(_e400_.w);
                                                let _e439_ = (_e438_ & 2139095040u);
                                                if (_e439_ == 2139095040u) {
                                                    phi_2141_ = true;
                                                } else {
                                                    phi_2141_ = (_e439_ == 0u);
                                                }
                                                let _e443_ = phi_2141_;
                                                let _e445_ = bitcast<f32>(select(_e438_, 0u, _e443_));
                                                let _e447_ = bitcast<u32>(_e409_.x);
                                                let _e448_ = (_e447_ & 2139095040u);
                                                if (_e448_ == 2139095040u) {
                                                    phi_2158_ = true;
                                                } else {
                                                    phi_2158_ = (_e448_ == 0u);
                                                }
                                                let _e452_ = phi_2158_;
                                                let _e454_ = bitcast<f32>(select(_e447_, 0u, _e452_));
                                                let _e456_ = bitcast<u32>(_e409_.y);
                                                let _e457_ = (_e456_ & 2139095040u);
                                                if (_e457_ == 2139095040u) {
                                                    phi_2175_ = true;
                                                } else {
                                                    phi_2175_ = (_e457_ == 0u);
                                                }
                                                let _e461_ = phi_2175_;
                                                let _e463_ = bitcast<f32>(select(_e456_, 0u, _e461_));
                                                let _e465_ = (0.5f * (_e418_ + _e427_));
                                                let _e467_ = (0.5f * (_e418_ - _e427_));
                                                let _e469_ = (0.5f * (_e436_ + _e445_));
                                                let _e471_ = (0.5f * (_e436_ - _e445_));
                                                let _e473_ = (0.5f * (_e454_ + _e463_));
                                                let _e475_ = (0.5f * (_e454_ - _e463_));
                                                let _e504_ = (((_e243_.x * _e465_) + (_e257_.x * _e469_)) + (_e271_.x * _e473_));
                                                let _e505_ = (((_e243_.y * _e465_) + (_e257_.y * _e469_)) + (_e271_.y * _e473_));
                                                let _e506_ = (((_e243_.z * _e465_) + (_e257_.z * _e469_)) + (_e271_.z * _e473_));
                                                let _e507_ = (((_e243_.w * _e465_) + (_e257_.w * _e469_)) + (_e271_.w * _e473_));
                                                let _e536_ = (((_e250_.x * _e467_) + (_e264_.x * _e471_)) + (_e278_.x * _e475_));
                                                let _e537_ = (((_e250_.y * _e467_) + (_e264_.y * _e471_)) + (_e278_.y * _e475_));
                                                let _e538_ = (((_e250_.z * _e467_) + (_e264_.z * _e471_)) + (_e278_.z * _e475_));
                                                let _e539_ = (((_e250_.w * _e467_) + (_e264_.w * _e471_)) + (_e278_.w * _e475_));
                                                let _e544_ = bitcast<u32>((_e504_ + _e536_));
                                                let _e545_ = (_e544_ & 2139095040u);
                                                if (_e545_ == 2139095040u) {
                                                    phi_2271_ = true;
                                                } else {
                                                    phi_2271_ = (_e545_ == 0u);
                                                }
                                                let _e549_ = phi_2271_;
                                                let _e552_ = bitcast<u32>((_e505_ + _e537_));
                                                let _e553_ = (_e552_ & 2139095040u);
                                                if (_e553_ == 2139095040u) {
                                                    phi_2287_ = true;
                                                } else {
                                                    phi_2287_ = (_e553_ == 0u);
                                                }
                                                let _e557_ = phi_2287_;
                                                let _e560_ = bitcast<u32>((_e506_ + _e538_));
                                                let _e561_ = (_e560_ & 2139095040u);
                                                if (_e561_ == 2139095040u) {
                                                    phi_2303_ = true;
                                                } else {
                                                    phi_2303_ = (_e561_ == 0u);
                                                }
                                                let _e565_ = phi_2303_;
                                                let _e568_ = bitcast<u32>((_e507_ + _e539_));
                                                let _e569_ = (_e568_ & 2139095040u);
                                                if (_e569_ == 2139095040u) {
                                                    phi_2319_ = true;
                                                } else {
                                                    phi_2319_ = (_e569_ == 0u);
                                                }
                                                let _e573_ = phi_2319_;
                                                let _e581_ = bitcast<u32>((_e504_ - _e536_));
                                                let _e582_ = (_e581_ & 2139095040u);
                                                if (_e582_ == 2139095040u) {
                                                    phi_2340_ = true;
                                                } else {
                                                    phi_2340_ = (_e582_ == 0u);
                                                }
                                                let _e586_ = phi_2340_;
                                                let _e589_ = bitcast<u32>((_e505_ - _e537_));
                                                let _e590_ = (_e589_ & 2139095040u);
                                                if (_e590_ == 2139095040u) {
                                                    phi_2356_ = true;
                                                } else {
                                                    phi_2356_ = (_e590_ == 0u);
                                                }
                                                let _e594_ = phi_2356_;
                                                let _e597_ = bitcast<u32>((_e506_ - _e538_));
                                                let _e598_ = (_e597_ & 2139095040u);
                                                if (_e598_ == 2139095040u) {
                                                    phi_2372_ = true;
                                                } else {
                                                    phi_2372_ = (_e598_ == 0u);
                                                }
                                                let _e602_ = phi_2372_;
                                                let _e605_ = bitcast<u32>((_e507_ - _e539_));
                                                let _e606_ = (_e605_ & 2139095040u);
                                                if (_e606_ == 2139095040u) {
                                                    phi_2388_ = true;
                                                } else {
                                                    phi_2388_ = (_e606_ == 0u);
                                                }
                                                let _e610_ = phi_2388_;
                                                phi_2396_ = type_28_(vec4<f32>(bitcast<f32>(select(_e544_, 0u, _e549_)), bitcast<f32>(select(_e552_, 0u, _e557_)), bitcast<f32>(select(_e560_, 0u, _e565_)), bitcast<f32>(select(_e568_, 0u, _e573_))), vec4<f32>(bitcast<f32>(select(_e581_, 0u, _e586_)), bitcast<f32>(select(_e589_, 0u, _e594_)), bitcast<f32>(select(_e597_, 0u, _e602_)), bitcast<f32>(select(_e605_, 0u, _e610_))));
                                            }
                                            let _e709_ = phi_2396_;
                                            phi_2567_ = _e709_.member_1_;
                                            phi_2568_ = _e709_.member;
                                            phi_2569_ = _e409_;
                                            phi_2570_ = _e400_;
                                        } else {
                                            let _e302_ = (_e299_ * _e286_);
                                            let _e303_ = (_e302_ < _e92_);
                                            if _e303_ {
                                                if _e303_ {
                                                } else {
                                                    break;
                                                }
                                                let _e306_ = inputs.member[_e302_];
                                                phi_2411_ = _e306_;
                                            } else {
                                                phi_2411_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e308_ = phi_2411_;
                                            let _e310_ = bitcast<u32>(_e308_.x);
                                            let _e311_ = (_e310_ & 2139095040u);
                                            if (_e311_ == 2139095040u) {
                                                phi_2423_ = true;
                                            } else {
                                                phi_2423_ = (_e311_ == 0u);
                                            }
                                            let _e315_ = phi_2423_;
                                            let _e319_ = bitcast<u32>(_e308_.y);
                                            let _e320_ = (_e319_ & 2139095040u);
                                            if (_e320_ == 2139095040u) {
                                                phi_2440_ = true;
                                            } else {
                                                phi_2440_ = (_e320_ == 0u);
                                            }
                                            let _e324_ = phi_2440_;
                                            let _e328_ = bitcast<u32>(_e308_.z);
                                            let _e329_ = (_e328_ & 2139095040u);
                                            if (_e329_ == 2139095040u) {
                                                phi_2457_ = true;
                                            } else {
                                                phi_2457_ = (_e329_ == 0u);
                                            }
                                            let _e333_ = phi_2457_;
                                            let _e337_ = bitcast<u32>(_e308_.w);
                                            let _e338_ = (_e337_ & 2139095040u);
                                            if (_e338_ == 2139095040u) {
                                                phi_2474_ = true;
                                            } else {
                                                phi_2474_ = (_e338_ == 0u);
                                            }
                                            let _e342_ = phi_2474_;
                                            if _e134_ {
                                                phi_2566_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e346_ = (_e302_ + 1u);
                                                let _e347_ = (_e346_ < _e92_);
                                                if _e347_ {
                                                    if _e347_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e350_ = inputs.member[_e346_];
                                                    phi_2496_ = _e350_;
                                                } else {
                                                    phi_2496_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e352_ = phi_2496_;
                                                let _e354_ = bitcast<u32>(_e352_.x);
                                                let _e355_ = (_e354_ & 2139095040u);
                                                if (_e355_ == 2139095040u) {
                                                    phi_2508_ = true;
                                                } else {
                                                    phi_2508_ = (_e355_ == 0u);
                                                }
                                                let _e359_ = phi_2508_;
                                                let _e363_ = bitcast<u32>(_e352_.y);
                                                let _e364_ = (_e363_ & 2139095040u);
                                                if (_e364_ == 2139095040u) {
                                                    phi_2525_ = true;
                                                } else {
                                                    phi_2525_ = (_e364_ == 0u);
                                                }
                                                let _e368_ = phi_2525_;
                                                let _e372_ = bitcast<u32>(_e352_.z);
                                                let _e373_ = (_e372_ & 2139095040u);
                                                if (_e373_ == 2139095040u) {
                                                    phi_2542_ = true;
                                                } else {
                                                    phi_2542_ = (_e373_ == 0u);
                                                }
                                                let _e377_ = phi_2542_;
                                                let _e381_ = bitcast<u32>(_e352_.w);
                                                let _e382_ = (_e381_ & 2139095040u);
                                                if (_e382_ == 2139095040u) {
                                                    phi_2559_ = true;
                                                } else {
                                                    phi_2559_ = (_e382_ == 0u);
                                                }
                                                let _e386_ = phi_2559_;
                                                phi_2566_ = vec4<f32>(bitcast<f32>(select(_e354_, 0u, _e359_)), bitcast<f32>(select(_e363_, 0u, _e368_)), bitcast<f32>(select(_e372_, 0u, _e377_)), bitcast<f32>(select(_e381_, 0u, _e386_)));
                                            }
                                            let _e391_ = phi_2566_;
                                            phi_2567_ = _e391_;
                                            phi_2568_ = vec4<f32>(bitcast<f32>(select(_e310_, 0u, _e315_)), bitcast<f32>(select(_e319_, 0u, _e324_)), bitcast<f32>(select(_e328_, 0u, _e333_)), bitcast<f32>(select(_e337_, 0u, _e342_)));
                                            phi_2569_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2570_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e713_ = phi_2567_;
                                        let _e715_ = phi_2568_;
                                        let _e717_ = phi_2569_;
                                        let _e719_ = phi_2570_;
                                        phi_2571_ = _e713_;
                                        phi_2572_ = _e715_;
                                        phi_2573_ = _e717_;
                                        phi_2574_ = _e719_;
                                    } else {
                                        phi_2571_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2572_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2573_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2574_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e721_ = phi_2571_;
                                    let _e723_ = phi_2572_;
                                    let _e725_ = phi_2573_;
                                    let _e727_ = phi_2574_;
                                    if _e291_ {
                                        if _e282_ {
                                            let _e728_ = (_e299_ * _e287_);
                                            if _e134_ {
                                                let _e756_ = (_e728_ < _e94_);
                                                if _e756_ {
                                                    if _e756_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e759_ = mod_inputs.member[_e728_];
                                                    phi_2596_ = _e759_;
                                                } else {
                                                    phi_2596_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e761_ = phi_2596_;
                                                let _e762_ = (_e728_ + 1u);
                                                let _e763_ = (_e762_ < _e94_);
                                                if _e763_ {
                                                    if _e763_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e766_ = mod_inputs.member[_e762_];
                                                    phi_2609_ = _e766_;
                                                } else {
                                                    phi_2609_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e768_ = phi_2609_;
                                                phi_2661_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_2662_ = _e768_;
                                                phi_2663_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_2664_ = _e761_;
                                            } else {
                                                let _e729_ = (_e728_ < _e94_);
                                                if _e729_ {
                                                    if _e729_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e732_ = mod_inputs.member[_e728_];
                                                    phi_2621_ = _e732_;
                                                } else {
                                                    phi_2621_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e734_ = phi_2621_;
                                                let _e735_ = (_e728_ + 1u);
                                                let _e736_ = (_e735_ < _e94_);
                                                if _e736_ {
                                                    if _e736_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e739_ = mod_inputs.member[_e735_];
                                                    phi_2634_ = _e739_;
                                                } else {
                                                    phi_2634_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e741_ = phi_2634_;
                                                let _e742_ = (_e728_ + 2u);
                                                let _e743_ = (_e742_ < _e94_);
                                                if _e743_ {
                                                    if _e743_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e746_ = mod_inputs.member[_e742_];
                                                    phi_2647_ = _e746_;
                                                } else {
                                                    phi_2647_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e748_ = phi_2647_;
                                                let _e749_ = (_e728_ + 3u);
                                                let _e750_ = (_e749_ < _e94_);
                                                if _e750_ {
                                                    if _e750_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e753_ = mod_inputs.member[_e749_];
                                                    phi_2660_ = _e753_;
                                                } else {
                                                    phi_2660_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e755_ = phi_2660_;
                                                phi_2661_ = _e755_;
                                                phi_2662_ = _e748_;
                                                phi_2663_ = _e741_;
                                                phi_2664_ = _e734_;
                                            }
                                            let _e770_ = phi_2661_;
                                            let _e772_ = phi_2662_;
                                            let _e774_ = phi_2663_;
                                            let _e776_ = phi_2664_;
                                            phi_2665_ = _e770_;
                                            phi_2666_ = _e772_;
                                            phi_2667_ = _e774_;
                                            phi_2668_ = _e776_;
                                        } else {
                                            phi_2665_ = vec4<f32>();
                                            phi_2666_ = vec4<f32>();
                                            phi_2667_ = vec4<f32>();
                                            phi_2668_ = vec4<f32>();
                                        }
                                        let _e778_ = phi_2665_;
                                        let _e780_ = phi_2666_;
                                        let _e782_ = phi_2667_;
                                        let _e784_ = phi_2668_;
                                        phi_2670_ = _e778_;
                                        phi_2671_ = _e780_;
                                        phi_2672_ = _e782_;
                                        phi_2673_ = _e784_;
                                        phi_2674_ = select(true, false, _e282_);
                                    } else {
                                        phi_2670_ = vec4<f32>();
                                        phi_2671_ = vec4<f32>();
                                        phi_2672_ = vec4<f32>();
                                        phi_2673_ = vec4<f32>();
                                        phi_2674_ = true;
                                    }
                                    let _e787_ = phi_2670_;
                                    let _e789_ = phi_2671_;
                                    let _e791_ = phi_2672_;
                                    let _e793_ = phi_2673_;
                                    let _e795_ = phi_2674_;
                                    let _e796_ = vec4(_e795_);
                                    let _e797_ = select(_e787_, vec4<f32>(0f, 0f, 0f, 0f), _e796_);
                                    let _e798_ = select(_e789_, vec4<f32>(0f, 0f, 0f, 0f), _e796_);
                                    let _e799_ = select(_e791_, vec4<f32>(0f, 0f, 0f, 0f), _e796_);
                                    let _e800_ = select(_e793_, vec4<f32>(0f, 0f, 0f, 0f), _e796_);
                                    let _e804_ = (((_e128_ * (_e122_ + 1u)) + _e143_) * 4u);
                                    let _e805_ = (_e804_ < _e98_);
                                    if _e805_ {
                                        if _e805_ {
                                        } else {
                                            break;
                                        }
                                        let _e808_ = tile_checkpoints.member[_e804_];
                                        phi_2697_ = _e808_;
                                    } else {
                                        phi_2697_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e810_ = phi_2697_;
                                    let _e811_ = (_e804_ + 1u);
                                    let _e812_ = (_e811_ < _e98_);
                                    if _e812_ {
                                        if _e812_ {
                                        } else {
                                            break;
                                        }
                                        let _e815_ = tile_checkpoints.member[_e811_];
                                        phi_2710_ = _e815_;
                                    } else {
                                        phi_2710_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e817_ = phi_2710_;
                                    let _e818_ = (_e804_ + 2u);
                                    let _e819_ = (_e818_ < _e98_);
                                    if _e819_ {
                                        if _e819_ {
                                        } else {
                                            break;
                                        }
                                        let _e822_ = tile_checkpoints.member[_e818_];
                                        phi_2723_ = _e822_;
                                    } else {
                                        phi_2723_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e824_ = phi_2723_;
                                    let _e825_ = (_e804_ + 3u);
                                    let _e826_ = (_e825_ < _e98_);
                                    if _e826_ {
                                        if _e826_ {
                                        } else {
                                            break;
                                        }
                                        let _e829_ = tile_checkpoints.member[_e825_];
                                        phi_2736_ = _e829_;
                                    } else {
                                        phi_2736_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e831_ = phi_2736_;
                                    phi_19199_ = false;
                                    phi_2738_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2741_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2743_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2745_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2747_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2749_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2751_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2753_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2755_ = 0u;
                                    loop {
                                        let _e833_ = phi_19199_;
                                        let _e835_ = phi_2738_;
                                        let _e837_ = phi_2741_;
                                        let _e839_ = phi_2743_;
                                        let _e841_ = phi_2745_;
                                        let _e843_ = phi_2747_;
                                        let _e845_ = phi_2749_;
                                        let _e847_ = phi_2751_;
                                        let _e849_ = phi_2753_;
                                        let _e851_ = phi_2755_;
                                        local_2_ = _e841_;
                                        local_3_ = _e841_;
                                        local_4_ = _e841_;
                                        local_5_ = _e841_;
                                        local_6_ = _e839_;
                                        local_7_ = _e839_;
                                        local_8_ = _e839_;
                                        local_9_ = _e839_;
                                        local_10_ = _e837_;
                                        local_11_ = _e837_;
                                        local_12_ = _e837_;
                                        local_13_ = _e837_;
                                        local_14_ = _e835_;
                                        local_15_ = _e835_;
                                        local_16_ = _e835_;
                                        local_17_ = _e835_;
                                        local_18_ = _e837_;
                                        local_19_ = _e837_;
                                        local_20_ = _e837_;
                                        local_21_ = _e837_;
                                        local_22_ = _e835_;
                                        local_23_ = _e835_;
                                        local_24_ = _e835_;
                                        local_25_ = _e835_;
                                        local_26_ = _e849_;
                                        local_27_ = _e849_;
                                        local_28_ = _e849_;
                                        local_29_ = _e849_;
                                        local_30_ = _e847_;
                                        local_31_ = _e847_;
                                        local_32_ = _e847_;
                                        local_33_ = _e847_;
                                        local_34_ = _e845_;
                                        local_35_ = _e845_;
                                        local_36_ = _e845_;
                                        local_37_ = _e845_;
                                        local_38_ = _e843_;
                                        local_39_ = _e843_;
                                        local_40_ = _e843_;
                                        local_41_ = _e843_;
                                        let _e852_ = (_e851_ < 4u);
                                        if _e852_ {
                                            let _e853_ = (_e851_ & 3u);
                                            switch bitcast<i32>(_e853_) {
                                                case 0: {
                                                    phi_2773_ = _e151_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2773_ = _e151_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2773_ = _e151_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2773_ = _e151_.w;
                                                    break;
                                                }
                                            }
                                            let _e860_ = phi_2773_;
                                            let _e861_ = bitcast<u32>(_e860_);
                                            let _e862_ = (_e861_ & 2139095040u);
                                            let _e863_ = (_e862_ == 2139095040u);
                                            if _e863_ {
                                                if ((_e861_ & 2147483647u) > 2139095040u) {
                                                    phi_2839_ = 0.00001f;
                                                } else {
                                                    if ((_e861_ & 2147483648u) == 0u) {
                                                        phi_2838_ = 64f;
                                                    } else {
                                                        phi_2838_ = 0.00001f;
                                                    }
                                                    let _e880_ = phi_2838_;
                                                    phi_2839_ = _e880_;
                                                }
                                                let _e882_ = phi_2839_;
                                                phi_2898_ = _e882_;
                                            } else {
                                                if (_e860_ < 0.00001f) {
                                                    phi_2897_ = 0.00001f;
                                                } else {
                                                    if (_e860_ > 64f) {
                                                        phi_2896_ = 64f;
                                                    } else {
                                                        if _e863_ {
                                                            phi_2890_ = true;
                                                        } else {
                                                            phi_2890_ = (_e862_ == 0u);
                                                        }
                                                        let _e868_ = phi_2890_;
                                                        phi_2896_ = bitcast<f32>(select(_e861_, 0u, _e868_));
                                                    }
                                                    let _e872_ = phi_2896_;
                                                    phi_2897_ = _e872_;
                                                }
                                                let _e874_ = phi_2897_;
                                                phi_2898_ = _e874_;
                                            }
                                            let _e884_ = phi_2898_;
                                            switch bitcast<i32>(_e853_) {
                                                case 0: {
                                                    phi_2909_ = _e158_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2909_ = _e158_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2909_ = _e158_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2909_ = _e158_.w;
                                                    break;
                                                }
                                            }
                                            let _e891_ = phi_2909_;
                                            let _e892_ = bitcast<u32>(_e891_);
                                            let _e893_ = (_e892_ & 2139095040u);
                                            let _e894_ = (_e893_ == 2139095040u);
                                            if _e894_ {
                                                if ((_e892_ & 2147483647u) > 2139095040u) {
                                                    phi_2975_ = 0f;
                                                } else {
                                                    if ((_e892_ & 2147483648u) == 0u) {
                                                        phi_2974_ = 8f;
                                                    } else {
                                                        phi_2974_ = 0f;
                                                    }
                                                    let _e911_ = phi_2974_;
                                                    phi_2975_ = _e911_;
                                                }
                                                let _e913_ = phi_2975_;
                                                phi_3034_ = _e913_;
                                            } else {
                                                if (_e891_ < 0f) {
                                                    phi_3033_ = 0f;
                                                } else {
                                                    if (_e891_ > 8f) {
                                                        phi_3032_ = 8f;
                                                    } else {
                                                        if _e894_ {
                                                            phi_3026_ = true;
                                                        } else {
                                                            phi_3026_ = (_e893_ == 0u);
                                                        }
                                                        let _e899_ = phi_3026_;
                                                        phi_3032_ = bitcast<f32>(select(_e892_, 0u, _e899_));
                                                    }
                                                    let _e903_ = phi_3032_;
                                                    phi_3033_ = _e903_;
                                                }
                                                let _e905_ = phi_3033_;
                                                phi_3034_ = _e905_;
                                            }
                                            let _e915_ = phi_3034_;
                                            switch bitcast<i32>(_e853_) {
                                                case 0: {
                                                    phi_3045_ = _e165_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_3045_ = _e165_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_3045_ = _e165_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_3045_ = _e165_.w;
                                                    break;
                                                }
                                            }
                                            let _e922_ = phi_3045_;
                                            let _e923_ = bitcast<u32>(_e922_);
                                            let _e924_ = (_e923_ & 2139095040u);
                                            let _e925_ = (_e924_ == 2139095040u);
                                            if _e925_ {
                                                if ((_e923_ & 2147483647u) > 2139095040u) {
                                                    phi_3112_ = 0f;
                                                } else {
                                                    if ((_e923_ & 2147483648u) == 0u) {
                                                        phi_3111_ = 5f;
                                                    } else {
                                                        phi_3111_ = -5f;
                                                    }
                                                    let _e942_ = phi_3111_;
                                                    phi_3112_ = _e942_;
                                                }
                                                let _e944_ = phi_3112_;
                                                phi_3171_ = _e944_;
                                            } else {
                                                if (_e922_ < -5f) {
                                                    phi_3170_ = -5f;
                                                } else {
                                                    if (_e922_ > 5f) {
                                                        phi_3169_ = 5f;
                                                    } else {
                                                        if _e925_ {
                                                            phi_3163_ = true;
                                                        } else {
                                                            phi_3163_ = (_e924_ == 0u);
                                                        }
                                                        let _e930_ = phi_3163_;
                                                        phi_3169_ = bitcast<f32>(select(_e923_, 0u, _e930_));
                                                    }
                                                    let _e934_ = phi_3169_;
                                                    phi_3170_ = _e934_;
                                                }
                                                let _e936_ = phi_3170_;
                                                phi_3171_ = _e936_;
                                            }
                                            let _e946_ = phi_3171_;
                                            switch bitcast<i32>(_e853_) {
                                                case 0: {
                                                    phi_3182_ = _e172_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_3182_ = _e172_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_3182_ = _e172_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_3182_ = _e172_.w;
                                                    break;
                                                }
                                            }
                                            let _e953_ = phi_3182_;
                                            let _e954_ = bitcast<u32>(_e953_);
                                            let _e955_ = (_e954_ & 2139095040u);
                                            let _e956_ = (_e955_ == 2139095040u);
                                            if _e956_ {
                                                if ((_e954_ & 2147483647u) > 2139095040u) {
                                                    phi_3249_ = 0f;
                                                } else {
                                                    if ((_e954_ & 2147483648u) == 0u) {
                                                        phi_3248_ = 5f;
                                                    } else {
                                                        phi_3248_ = -5f;
                                                    }
                                                    let _e973_ = phi_3248_;
                                                    phi_3249_ = _e973_;
                                                }
                                                let _e975_ = phi_3249_;
                                                phi_3308_ = _e975_;
                                            } else {
                                                if (_e953_ < -5f) {
                                                    phi_3307_ = -5f;
                                                } else {
                                                    if (_e953_ > 5f) {
                                                        phi_3306_ = 5f;
                                                    } else {
                                                        if _e956_ {
                                                            phi_3300_ = true;
                                                        } else {
                                                            phi_3300_ = (_e955_ == 0u);
                                                        }
                                                        let _e961_ = phi_3300_;
                                                        phi_3306_ = bitcast<f32>(select(_e954_, 0u, _e961_));
                                                    }
                                                    let _e965_ = phi_3306_;
                                                    phi_3307_ = _e965_;
                                                }
                                                let _e967_ = phi_3307_;
                                                phi_3308_ = _e967_;
                                            }
                                            let _e977_ = phi_3308_;
                                            switch bitcast<i32>(_e853_) {
                                                case 0: {
                                                    phi_3319_ = _e179_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_3319_ = _e179_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_3319_ = _e179_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_3319_ = _e179_.w;
                                                    break;
                                                }
                                            }
                                            let _e984_ = phi_3319_;
                                            let _e985_ = bitcast<u32>(_e984_);
                                            let _e986_ = (_e985_ & 2139095040u);
                                            let _e987_ = (_e986_ == 2139095040u);
                                            if _e987_ {
                                                if ((_e985_ & 2147483647u) > 2139095040u) {
                                                    phi_3385_ = 0f;
                                                } else {
                                                    if ((_e985_ & 2147483648u) == 0u) {
                                                        phi_3384_ = 16f;
                                                    } else {
                                                        phi_3384_ = 0f;
                                                    }
                                                    let _e1004_ = phi_3384_;
                                                    phi_3385_ = _e1004_;
                                                }
                                                let _e1006_ = phi_3385_;
                                                phi_3444_ = _e1006_;
                                            } else {
                                                if (_e984_ < 0f) {
                                                    phi_3443_ = 0f;
                                                } else {
                                                    if (_e984_ > 16f) {
                                                        phi_3442_ = 16f;
                                                    } else {
                                                        if _e987_ {
                                                            phi_3436_ = true;
                                                        } else {
                                                            phi_3436_ = (_e986_ == 0u);
                                                        }
                                                        let _e992_ = phi_3436_;
                                                        phi_3442_ = bitcast<f32>(select(_e985_, 0u, _e992_));
                                                    }
                                                    let _e996_ = phi_3442_;
                                                    phi_3443_ = _e996_;
                                                }
                                                let _e998_ = phi_3443_;
                                                phi_3444_ = _e998_;
                                            }
                                            let _e1008_ = phi_3444_;
                                            if _e291_ {
                                                switch bitcast<i32>(_e853_) {
                                                    case 0: {
                                                        phi_3458_ = _e723_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3458_ = _e723_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3458_ = _e723_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3458_ = _e723_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1015_ = phi_3458_;
                                                phi_3459_ = _e1015_;
                                            } else {
                                                phi_3459_ = 0f;
                                            }
                                            let _e1017_ = phi_3459_;
                                            if _e291_ {
                                                if _e134_ {
                                                    phi_3477_ = f32();
                                                } else {
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_3476_ = _e721_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3476_ = _e721_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3476_ = _e721_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3476_ = _e721_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1024_ = phi_3476_;
                                                    phi_3477_ = _e1024_;
                                                }
                                                let _e1026_ = phi_3477_;
                                                phi_3478_ = _e1026_;
                                            } else {
                                                phi_3478_ = f32();
                                            }
                                            let _e1028_ = phi_3478_;
                                            let _e1030_ = select(_e1028_, 0f, select(true, _e134_, _e291_));
                                            if _e282_ {
                                                if (_e946_ == 0f) {
                                                    let _e1032_ = (_e977_ == 0f);
                                                    if _e1032_ {
                                                        phi_3496_ = (_e1008_ == 0f);
                                                    } else {
                                                        phi_3496_ = bool();
                                                    }
                                                    let _e1035_ = phi_3496_;
                                                    phi_3498_ = _e1035_;
                                                    phi_3499_ = select(true, false, _e1032_);
                                                } else {
                                                    phi_3498_ = bool();
                                                    phi_3499_ = true;
                                                }
                                                let _e1038_ = phi_3498_;
                                                let _e1040_ = phi_3499_;
                                                let _e1041_ = select(_e1038_, false, _e1040_);
                                                if _e1041_ {
                                                    phi_19546_ = _e833_;
                                                    phi_6230_ = vec4<f32>();
                                                    phi_6231_ = vec4<f32>();
                                                    phi_6232_ = vec4<f32>();
                                                    phi_6233_ = vec4<f32>();
                                                    phi_6234_ = vec4<f32>();
                                                    phi_6235_ = vec4<f32>();
                                                    phi_6236_ = vec4<f32>();
                                                    phi_6237_ = vec4<f32>();
                                                } else {
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_3517_ = _e800_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3517_ = _e800_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3517_ = _e800_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3517_ = _e800_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1048_ = phi_3517_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_3528_ = _e798_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3528_ = _e798_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3528_ = _e798_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3528_ = _e798_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1055_ = phi_3528_;
                                                    let _e1056_ = bitcast<u32>(_e1048_);
                                                    let _e1057_ = (_e1056_ & 2139095040u);
                                                    let _e1058_ = (_e1057_ == 2139095040u);
                                                    if _e1058_ {
                                                        if ((_e1056_ & 2147483647u) > 2139095040u) {
                                                            phi_3595_ = 0f;
                                                        } else {
                                                            if ((_e1056_ & 2147483648u) == 0u) {
                                                                phi_3594_ = 64f;
                                                            } else {
                                                                phi_3594_ = -64f;
                                                            }
                                                            let _e1075_ = phi_3594_;
                                                            phi_3595_ = _e1075_;
                                                        }
                                                        let _e1077_ = phi_3595_;
                                                        phi_3654_ = _e1077_;
                                                    } else {
                                                        if (_e1048_ < -64f) {
                                                            phi_3653_ = -64f;
                                                        } else {
                                                            if (_e1048_ > 64f) {
                                                                phi_3652_ = 64f;
                                                            } else {
                                                                if _e1058_ {
                                                                    phi_3646_ = true;
                                                                } else {
                                                                    phi_3646_ = (_e1057_ == 0u);
                                                                }
                                                                let _e1063_ = phi_3646_;
                                                                phi_3652_ = bitcast<f32>(select(_e1056_, 0u, _e1063_));
                                                            }
                                                            let _e1067_ = phi_3652_;
                                                            phi_3653_ = _e1067_;
                                                        }
                                                        let _e1069_ = phi_3653_;
                                                        phi_3654_ = _e1069_;
                                                    }
                                                    let _e1079_ = phi_3654_;
                                                    let _e1080_ = bitcast<u32>(_e1055_);
                                                    let _e1081_ = (_e1080_ & 2139095040u);
                                                    let _e1082_ = (_e1081_ == 2139095040u);
                                                    if _e1082_ {
                                                        if ((_e1080_ & 2147483647u) > 2139095040u) {
                                                            phi_3721_ = 0f;
                                                        } else {
                                                            if ((_e1080_ & 2147483648u) == 0u) {
                                                                phi_3720_ = 64f;
                                                            } else {
                                                                phi_3720_ = -64f;
                                                            }
                                                            let _e1099_ = phi_3720_;
                                                            phi_3721_ = _e1099_;
                                                        }
                                                        let _e1101_ = phi_3721_;
                                                        phi_3780_ = _e1101_;
                                                    } else {
                                                        if (_e1055_ < -64f) {
                                                            phi_3779_ = -64f;
                                                        } else {
                                                            if (_e1055_ > 64f) {
                                                                phi_3778_ = 64f;
                                                            } else {
                                                                if _e1082_ {
                                                                    phi_3772_ = true;
                                                                } else {
                                                                    phi_3772_ = (_e1081_ == 0u);
                                                                }
                                                                let _e1087_ = phi_3772_;
                                                                phi_3778_ = bitcast<f32>(select(_e1080_, 0u, _e1087_));
                                                            }
                                                            let _e1091_ = phi_3778_;
                                                            phi_3779_ = _e1091_;
                                                        }
                                                        let _e1093_ = phi_3779_;
                                                        phi_3780_ = _e1093_;
                                                    }
                                                    let _e1103_ = phi_3780_;
                                                    let _e1106_ = ((_e946_ * _e1079_) + (_e977_ * _e1103_));
                                                    let _e1108_ = select(-5f, _e1106_, (_e1106_ >= -5f));
                                                    let _e1110_ = select(5f, _e1108_, (_e1108_ <= 5f));
                                                    let _e1112_ = bitcast<u32>((_e1110_ + 12582912f));
                                                    let _e1116_ = (_e1110_ - f32((bitcast<i32>(_e1112_) - 1262485504i)));
                                                    let _e1132_ = (_e884_ * (bitcast<f32>(((_e1112_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1116_)) * _e1116_)) * _e1116_)) * _e1116_)) * _e1116_))));
                                                    let _e1133_ = bitcast<u32>(_e1132_);
                                                    let _e1134_ = (_e1133_ & 2139095040u);
                                                    let _e1135_ = (_e1134_ == 2139095040u);
                                                    if _e1135_ {
                                                        if ((_e1133_ & 2147483647u) > 2139095040u) {
                                                            phi_3888_ = 0.00001f;
                                                        } else {
                                                            if ((_e1133_ & 2147483648u) == 0u) {
                                                                phi_3887_ = 64f;
                                                            } else {
                                                                phi_3887_ = 0.00001f;
                                                            }
                                                            let _e1152_ = phi_3887_;
                                                            phi_3888_ = _e1152_;
                                                        }
                                                        let _e1154_ = phi_3888_;
                                                        phi_3947_ = _e1154_;
                                                    } else {
                                                        if (_e1132_ < 0.00001f) {
                                                            phi_3946_ = 0.00001f;
                                                        } else {
                                                            if (_e1132_ > 64f) {
                                                                phi_3945_ = 64f;
                                                            } else {
                                                                if _e1135_ {
                                                                    phi_3939_ = true;
                                                                } else {
                                                                    phi_3939_ = (_e1134_ == 0u);
                                                                }
                                                                let _e1140_ = phi_3939_;
                                                                phi_3945_ = bitcast<f32>(select(_e1133_, 0u, _e1140_));
                                                            }
                                                            let _e1144_ = phi_3945_;
                                                            phi_3946_ = _e1144_;
                                                        }
                                                        let _e1146_ = phi_3946_;
                                                        phi_3947_ = _e1146_;
                                                    }
                                                    let _e1156_ = phi_3947_;
                                                    let _e1160_ = (_e915_ + (_e1008_ * select(0f, _e1079_, (_e1079_ > 0f))));
                                                    let _e1161_ = bitcast<u32>(_e1160_);
                                                    let _e1162_ = (_e1161_ & 2139095040u);
                                                    let _e1163_ = (_e1162_ == 2139095040u);
                                                    if _e1163_ {
                                                        if ((_e1161_ & 2147483647u) > 2139095040u) {
                                                            phi_4024_ = 0f;
                                                        } else {
                                                            if ((_e1161_ & 2147483648u) == 0u) {
                                                                phi_4023_ = 64f;
                                                            } else {
                                                                phi_4023_ = 0f;
                                                            }
                                                            let _e1180_ = phi_4023_;
                                                            phi_4024_ = _e1180_;
                                                        }
                                                        let _e1182_ = phi_4024_;
                                                        phi_4083_ = _e1182_;
                                                    } else {
                                                        if (_e1160_ < 0f) {
                                                            phi_4082_ = 0f;
                                                        } else {
                                                            if (_e1160_ > 64f) {
                                                                phi_4081_ = 64f;
                                                            } else {
                                                                if _e1163_ {
                                                                    phi_4075_ = true;
                                                                } else {
                                                                    phi_4075_ = (_e1162_ == 0u);
                                                                }
                                                                let _e1168_ = phi_4075_;
                                                                phi_4081_ = bitcast<f32>(select(_e1161_, 0u, _e1168_));
                                                            }
                                                            let _e1172_ = phi_4081_;
                                                            phi_4082_ = _e1172_;
                                                        }
                                                        let _e1174_ = phi_4082_;
                                                        phi_4083_ = _e1174_;
                                                    }
                                                    let _e1184_ = phi_4083_;
                                                    let _e1187_ = (1f + (_e1156_ * (_e1156_ + _e1184_)));
                                                    let _e1190_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1187_)));
                                                    let _e1194_ = (_e1190_ + (_e1190_ * (1f - (_e1187_ * _e1190_))));
                                                    let _e1198_ = (_e1194_ + (_e1194_ * (1f - (_e1187_ * _e1194_))));
                                                    let _e1199_ = (_e1156_ * _e1198_);
                                                    let _e1200_ = (_e1156_ * _e1199_);
                                                    if _e291_ {
                                                        let _e1201_ = (_e1199_ + _e1199_);
                                                        let _e1202_ = (_e1200_ + _e1200_);
                                                        phi_4113_ = type_24_(((_e1198_ + _e1198_) - 1f), -(_e1201_), _e1201_, (1f - _e1202_), (_e1201_ * _e1017_), (_e1202_ * _e1017_));
                                                    } else {
                                                        phi_4113_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1211_ = phi_4113_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_4124_ = _e810_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4124_ = _e810_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4124_ = _e810_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4124_ = _e810_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1218_ = phi_4124_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_4135_ = _e817_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4135_ = _e817_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4135_ = _e817_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4135_ = _e817_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1225_ = phi_4135_;
                                                    let _e1227_ = (_e108_ & 255u);
                                                    let _e1229_ = (_e1227_ >> bitcast<u32>(1i));
                                                    let _e1231_ = ((_e1227_ & 1u) != 0u);
                                                    if _e1231_ {
                                                    } else {
                                                        let _e1232_ = (_e1229_ & 127u);
                                                        if (_e1232_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1232_] = _e1211_.member;
                                                        let _e1237_ = (128u + _e1232_);
                                                        if (_e1237_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1237_] = _e1211_.member_1_;
                                                        let _e1241_ = (256u + _e1232_);
                                                        if (_e1241_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1241_] = _e1211_.member_2_;
                                                        let _e1245_ = (384u + _e1232_);
                                                        if (_e1245_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1245_] = _e1211_.member_3_;
                                                        let _e1249_ = (512u + _e1232_);
                                                        if (_e1249_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1249_] = _e1211_.member_4_;
                                                        let _e1253_ = (640u + _e1232_);
                                                        if (_e1253_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1253_] = _e1211_.member_5_;
                                                    }
                                                    workgroupBarrier();
                                                    if _e1231_ {
                                                        let _e1256_ = (_e1229_ & 127u);
                                                        if (_e1256_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1259_ = scan_scratch[_e1256_];
                                                        let _e1260_ = (128u + _e1256_);
                                                        if (_e1260_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1263_ = scan_scratch[_e1260_];
                                                        let _e1264_ = (256u + _e1256_);
                                                        if (_e1264_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1267_ = scan_scratch[_e1264_];
                                                        let _e1268_ = (384u + _e1256_);
                                                        if (_e1268_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1271_ = scan_scratch[_e1268_];
                                                        let _e1272_ = (512u + _e1256_);
                                                        if (_e1272_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1275_ = scan_scratch[_e1272_];
                                                        let _e1276_ = (640u + _e1256_);
                                                        if (_e1276_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1279_ = scan_scratch[_e1276_];
                                                        phi_4281_ = type_24_(((_e1211_.member * _e1259_) + (_e1211_.member_1_ * _e1267_)), ((_e1211_.member * _e1263_) + (_e1211_.member_1_ * _e1271_)), ((_e1211_.member_2_ * _e1259_) + (_e1211_.member_3_ * _e1267_)), ((_e1211_.member_2_ * _e1263_) + (_e1211_.member_3_ * _e1271_)), (((_e1211_.member * _e1275_) + (_e1211_.member_1_ * _e1279_)) + _e1211_.member_4_), (((_e1211_.member_2_ * _e1275_) + (_e1211_.member_3_ * _e1279_)) + _e1211_.member_5_));
                                                        phi_4282_ = type_24_(_e1259_, _e1263_, _e1267_, _e1271_, _e1275_, _e1279_);
                                                    } else {
                                                        phi_4281_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        phi_4282_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1309_ = phi_4281_;
                                                    let _e1311_ = phi_4282_;
                                                    workgroupBarrier();
                                                    if _e1231_ {
                                                        let _e1312_ = (_e1229_ & 127u);
                                                        if (_e1312_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1312_] = _e1309_.member;
                                                        let _e1317_ = (128u + _e1312_);
                                                        if (_e1317_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1317_] = _e1309_.member_1_;
                                                        let _e1321_ = (256u + _e1312_);
                                                        if (_e1321_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1321_] = _e1309_.member_2_;
                                                        let _e1325_ = (384u + _e1312_);
                                                        if (_e1325_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1325_] = _e1309_.member_3_;
                                                        let _e1329_ = (512u + _e1312_);
                                                        if (_e1329_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1329_] = _e1309_.member_4_;
                                                        let _e1333_ = (640u + _e1312_);
                                                        if (_e1333_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1333_] = _e1309_.member_5_;
                                                    }
                                                    workgroupBarrier();
                                                    let _e1336_ = (_e1227_ < 128u);
                                                    if _e1336_ {
                                                        let _e1337_ = (_e1227_ & 127u);
                                                        if (_e1337_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1340_ = scan_scratch[_e1337_];
                                                        let _e1341_ = (128u + _e1337_);
                                                        if (_e1341_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1344_ = scan_scratch[_e1341_];
                                                        let _e1345_ = (256u + _e1337_);
                                                        if (_e1345_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1348_ = scan_scratch[_e1345_];
                                                        let _e1349_ = (384u + _e1337_);
                                                        if (_e1349_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1352_ = scan_scratch[_e1349_];
                                                        let _e1353_ = (512u + _e1337_);
                                                        if (_e1353_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1356_ = scan_scratch[_e1353_];
                                                        let _e1357_ = (640u + _e1337_);
                                                        if (_e1357_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1360_ = scan_scratch[_e1357_];
                                                        phi_4388_ = type_24_(_e1340_, _e1344_, _e1348_, _e1352_, _e1356_, _e1360_);
                                                    } else {
                                                        phi_4388_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1363_ = phi_4388_;
                                                    phi_4390_ = 1u;
                                                    phi_4393_ = _e1363_;
                                                    loop {
                                                        let _e1365_ = phi_4390_;
                                                        let _e1367_ = phi_4393_;
                                                        let _e1368_ = (_e1365_ < 128u);
                                                        if _e1368_ {
                                                            if _e1336_ {
                                                                let _e1369_ = (_e1227_ >= _e1365_);
                                                                if _e1369_ {
                                                                    let _e1371_ = ((_e1227_ - _e1365_) & 127u);
                                                                    if (_e1371_ < 1024u) {
                                                                    } else {
                                                                        phi_19131_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1374_ = scan_scratch[_e1371_];
                                                                    let _e1375_ = (128u + _e1371_);
                                                                    if (_e1375_ < 1024u) {
                                                                    } else {
                                                                        phi_19131_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1378_ = scan_scratch[_e1375_];
                                                                    let _e1379_ = (256u + _e1371_);
                                                                    if (_e1379_ < 1024u) {
                                                                    } else {
                                                                        phi_19131_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1382_ = scan_scratch[_e1379_];
                                                                    let _e1383_ = (384u + _e1371_);
                                                                    if (_e1383_ < 1024u) {
                                                                    } else {
                                                                        phi_19131_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1386_ = scan_scratch[_e1383_];
                                                                    let _e1387_ = (512u + _e1371_);
                                                                    if (_e1387_ < 1024u) {
                                                                    } else {
                                                                        phi_19131_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1390_ = scan_scratch[_e1387_];
                                                                    let _e1391_ = (640u + _e1371_);
                                                                    if (_e1391_ < 1024u) {
                                                                    } else {
                                                                        phi_19131_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1394_ = scan_scratch[_e1391_];
                                                                    phi_4493_ = type_24_(((_e1367_.member * _e1374_) + (_e1367_.member_1_ * _e1382_)), ((_e1367_.member * _e1378_) + (_e1367_.member_1_ * _e1386_)), ((_e1367_.member_2_ * _e1374_) + (_e1367_.member_3_ * _e1382_)), ((_e1367_.member_2_ * _e1378_) + (_e1367_.member_3_ * _e1386_)), (((_e1367_.member * _e1390_) + (_e1367_.member_1_ * _e1394_)) + _e1367_.member_4_), (((_e1367_.member_2_ * _e1390_) + (_e1367_.member_3_ * _e1394_)) + _e1367_.member_5_));
                                                                } else {
                                                                    phi_4493_ = type_24_();
                                                                }
                                                                let _e1423_ = phi_4493_;
                                                                phi_4495_ = _e1423_;
                                                                phi_4496_ = select(true, false, _e1369_);
                                                            } else {
                                                                phi_4495_ = type_24_();
                                                                phi_4496_ = true;
                                                            }
                                                            let _e1426_ = phi_4495_;
                                                            let _e1428_ = phi_4496_;
                                                            if _e1428_ {
                                                                phi_4500_ = _e1367_;
                                                            } else {
                                                                phi_4500_ = _e1426_;
                                                            }
                                                            let _e1430_ = phi_4500_;
                                                            workgroupBarrier();
                                                            if _e1336_ {
                                                                let _e1431_ = (_e1227_ & 127u);
                                                                if (_e1431_ < 1024u) {
                                                                } else {
                                                                    phi_19131_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1431_] = _e1430_.member;
                                                                let _e1436_ = (128u + _e1431_);
                                                                if (_e1436_ < 1024u) {
                                                                } else {
                                                                    phi_19131_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1436_] = _e1430_.member_1_;
                                                                let _e1440_ = (256u + _e1431_);
                                                                if (_e1440_ < 1024u) {
                                                                } else {
                                                                    phi_19131_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1440_] = _e1430_.member_2_;
                                                                let _e1444_ = (384u + _e1431_);
                                                                if (_e1444_ < 1024u) {
                                                                } else {
                                                                    phi_19131_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1444_] = _e1430_.member_3_;
                                                                let _e1448_ = (512u + _e1431_);
                                                                if (_e1448_ < 1024u) {
                                                                } else {
                                                                    phi_19131_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1448_] = _e1430_.member_4_;
                                                                let _e1452_ = (640u + _e1431_);
                                                                if (_e1452_ < 1024u) {
                                                                } else {
                                                                    phi_19131_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1452_] = _e1430_.member_5_;
                                                                phi_4553_ = _e1430_;
                                                            } else {
                                                                phi_4553_ = _e1367_;
                                                            }
                                                            let _e1456_ = phi_4553_;
                                                            workgroupBarrier();
                                                            phi_4391_ = (_e1365_ << bitcast<u32>(1i));
                                                            phi_4394_ = _e1456_;
                                                        } else {
                                                            phi_4391_ = u32();
                                                            phi_4394_ = type_24_();
                                                        }
                                                        let _e1460_ = phi_4391_;
                                                        let _e1462_ = phi_4394_;
                                                        phi_4390_ = _e1460_;
                                                        phi_4393_ = _e1462_;
                                                        phi_19131_ = _e833_;
                                                        if !(_e1368_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e1465_ = phi_19131_;
                                                    phi_19578_ = _e1465_;
                                                    if _e1465_ {
                                                        break;
                                                    }
                                                    let _e1466_ = (_e1229_ == 0u);
                                                    if _e1466_ {
                                                        phi_4617_ = array<f32, 2>(_e1218_, _e1225_);
                                                    } else {
                                                        let _e1468_ = ((_e1229_ - 1u) & 127u);
                                                        if (_e1468_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1471_ = scan_scratch[_e1468_];
                                                        let _e1472_ = (128u + _e1468_);
                                                        if (_e1472_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1475_ = scan_scratch[_e1472_];
                                                        let _e1476_ = (256u + _e1468_);
                                                        if (_e1476_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1479_ = scan_scratch[_e1476_];
                                                        let _e1480_ = (384u + _e1468_);
                                                        if (_e1480_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1483_ = scan_scratch[_e1480_];
                                                        let _e1484_ = (512u + _e1468_);
                                                        if (_e1484_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1487_ = scan_scratch[_e1484_];
                                                        let _e1488_ = (640u + _e1468_);
                                                        if (_e1488_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e1491_ = scan_scratch[_e1488_];
                                                        phi_4617_ = array<f32, 2>((((_e1471_ * _e1218_) + (_e1475_ * _e1225_)) + _e1487_), (((_e1479_ * _e1218_) + (_e1483_ * _e1225_)) + _e1491_));
                                                    }
                                                    let _e1502_ = phi_4617_;
                                                    if _e1231_ {
                                                        phi_4640_ = array<f32, 2>((((_e1311_.member * _e1502_[0]) + (_e1311_.member_1_ * _e1502_[1])) + _e1311_.member_4_), (((_e1311_.member_2_ * _e1502_[0]) + (_e1311_.member_3_ * _e1502_[1])) + _e1311_.member_5_));
                                                    } else {
                                                        phi_4640_ = _e1502_;
                                                    }
                                                    let _e1521_ = phi_4640_;
                                                    workgroupBarrier();
                                                    let _e1522_ = (_e297_ == 0u);
                                                    if _e1522_ {
                                                        phi_4699_ = 0u;
                                                    } else {
                                                        if (_e297_ <= 256u) {
                                                            phi_4698_ = (_e297_ - 1u);
                                                        } else {
                                                            phi_4698_ = 255u;
                                                        }
                                                        let _e1526_ = phi_4698_;
                                                        phi_4699_ = _e1526_;
                                                    }
                                                    let _e1528_ = phi_4699_;
                                                    if _e1522_ {
                                                        if (_e1227_ == 0u) {
                                                            scan_scratch[0] = _e1218_;
                                                            scan_scratch[1] = _e1225_;
                                                        }
                                                    } else {
                                                        if (_e1227_ == _e1528_) {
                                                            let _e1546_ = bitcast<u32>((((_e1211_.member * _e1521_[0]) + (_e1211_.member_1_ * _e1521_[1])) + _e1211_.member_4_));
                                                            let _e1547_ = (_e1546_ & 2139095040u);
                                                            if (_e1547_ == 2139095040u) {
                                                                phi_4742_ = true;
                                                            } else {
                                                                phi_4742_ = (_e1547_ == 0u);
                                                            }
                                                            let _e1551_ = phi_4742_;
                                                            scan_scratch[0] = bitcast<f32>(select(_e1546_, 0u, _e1551_));
                                                            let _e1555_ = bitcast<u32>((((_e1211_.member_2_ * _e1521_[0]) + (_e1211_.member_3_ * _e1521_[1])) + _e1211_.member_5_));
                                                            let _e1556_ = (_e1555_ & 2139095040u);
                                                            if (_e1556_ == 2139095040u) {
                                                                phi_4759_ = true;
                                                            } else {
                                                                phi_4759_ = (_e1556_ == 0u);
                                                            }
                                                            let _e1560_ = phi_4759_;
                                                            scan_scratch[1] = bitcast<f32>(select(_e1555_, 0u, _e1560_));
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_4781_ = vec4<f32>(_e1521_[0], _e849_.y, _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4781_ = vec4<f32>(_e849_.x, _e1521_[0], _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4781_ = vec4<f32>(_e849_.x, _e849_.y, _e1521_[0], _e849_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4781_ = vec4<f32>(_e849_.x, _e849_.y, _e849_.z, _e1521_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e1590_ = phi_4781_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_4793_ = vec4<f32>(_e1521_[1], _e847_.y, _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4793_ = vec4<f32>(_e847_.x, _e1521_[1], _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4793_ = vec4<f32>(_e847_.x, _e847_.y, _e1521_[1], _e847_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4793_ = vec4<f32>(_e847_.x, _e847_.y, _e847_.z, _e1521_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e1614_ = phi_4793_;
                                                    if _e291_ {
                                                        let _e1615_ = (_e1017_ - _e1521_[1]);
                                                        let _e1619_ = bitcast<u32>(((_e1198_ * _e1521_[0]) + (_e1199_ * _e1615_)));
                                                        let _e1620_ = (_e1619_ & 2139095040u);
                                                        if (_e1620_ == 2139095040u) {
                                                            phi_4813_ = true;
                                                        } else {
                                                            phi_4813_ = (_e1620_ == 0u);
                                                        }
                                                        let _e1624_ = phi_4813_;
                                                        let _e1626_ = bitcast<f32>(select(_e1619_, 0u, _e1624_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_4829_ = vec4<f32>(_e1626_, _e839_.y, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4829_ = vec4<f32>(_e839_.x, _e1626_, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4829_ = vec4<f32>(_e839_.x, _e839_.y, _e1626_, _e839_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4829_ = vec4<f32>(_e839_.x, _e839_.y, _e839_.z, _e1626_);
                                                                break;
                                                            }
                                                        }
                                                        let _e1649_ = phi_4829_;
                                                        let _e1654_ = bitcast<u32>(((_e1521_[1] + (_e1199_ * _e1521_[0])) + (_e1200_ * _e1615_)));
                                                        let _e1655_ = (_e1654_ & 2139095040u);
                                                        if (_e1655_ == 2139095040u) {
                                                            phi_4846_ = true;
                                                        } else {
                                                            phi_4846_ = (_e1655_ == 0u);
                                                        }
                                                        let _e1659_ = phi_4846_;
                                                        let _e1661_ = bitcast<f32>(select(_e1654_, 0u, _e1659_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_4862_ = vec4<f32>(_e1661_, _e841_.y, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4862_ = vec4<f32>(_e841_.x, _e1661_, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4862_ = vec4<f32>(_e841_.x, _e841_.y, _e1661_, _e841_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4862_ = vec4<f32>(_e841_.x, _e841_.y, _e841_.z, _e1661_);
                                                                break;
                                                            }
                                                        }
                                                        let _e1684_ = phi_4862_;
                                                        phi_4863_ = _e1649_;
                                                        phi_4864_ = _e1684_;
                                                    } else {
                                                        phi_4863_ = _e839_;
                                                        phi_4864_ = _e841_;
                                                    }
                                                    let _e1686_ = phi_4863_;
                                                    let _e1688_ = phi_4864_;
                                                    if _e134_ {
                                                        phi_19547_ = _e1465_;
                                                        phi_6226_ = _e835_;
                                                        phi_6227_ = _e837_;
                                                        phi_6228_ = _e843_;
                                                        phi_6229_ = _e845_;
                                                    } else {
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_4878_ = _e799_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4878_ = _e799_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4878_ = _e799_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4878_ = _e799_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1695_ = phi_4878_;
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_4889_ = _e797_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4889_ = _e797_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4889_ = _e797_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4889_ = _e797_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1702_ = phi_4889_;
                                                        let _e1703_ = bitcast<u32>(_e1695_);
                                                        let _e1704_ = (_e1703_ & 2139095040u);
                                                        let _e1705_ = (_e1704_ == 2139095040u);
                                                        if _e1705_ {
                                                            if ((_e1703_ & 2147483647u) > 2139095040u) {
                                                                phi_4956_ = 0f;
                                                            } else {
                                                                if ((_e1703_ & 2147483648u) == 0u) {
                                                                    phi_4955_ = 64f;
                                                                } else {
                                                                    phi_4955_ = -64f;
                                                                }
                                                                let _e1722_ = phi_4955_;
                                                                phi_4956_ = _e1722_;
                                                            }
                                                            let _e1724_ = phi_4956_;
                                                            phi_5015_ = _e1724_;
                                                        } else {
                                                            if (_e1695_ < -64f) {
                                                                phi_5014_ = -64f;
                                                            } else {
                                                                if (_e1695_ > 64f) {
                                                                    phi_5013_ = 64f;
                                                                } else {
                                                                    if _e1705_ {
                                                                        phi_5007_ = true;
                                                                    } else {
                                                                        phi_5007_ = (_e1704_ == 0u);
                                                                    }
                                                                    let _e1710_ = phi_5007_;
                                                                    phi_5013_ = bitcast<f32>(select(_e1703_, 0u, _e1710_));
                                                                }
                                                                let _e1714_ = phi_5013_;
                                                                phi_5014_ = _e1714_;
                                                            }
                                                            let _e1716_ = phi_5014_;
                                                            phi_5015_ = _e1716_;
                                                        }
                                                        let _e1726_ = phi_5015_;
                                                        let _e1727_ = bitcast<u32>(_e1702_);
                                                        let _e1728_ = (_e1727_ & 2139095040u);
                                                        let _e1729_ = (_e1728_ == 2139095040u);
                                                        if _e1729_ {
                                                            if ((_e1727_ & 2147483647u) > 2139095040u) {
                                                                phi_5082_ = 0f;
                                                            } else {
                                                                if ((_e1727_ & 2147483648u) == 0u) {
                                                                    phi_5081_ = 64f;
                                                                } else {
                                                                    phi_5081_ = -64f;
                                                                }
                                                                let _e1746_ = phi_5081_;
                                                                phi_5082_ = _e1746_;
                                                            }
                                                            let _e1748_ = phi_5082_;
                                                            phi_5141_ = _e1748_;
                                                        } else {
                                                            if (_e1702_ < -64f) {
                                                                phi_5140_ = -64f;
                                                            } else {
                                                                if (_e1702_ > 64f) {
                                                                    phi_5139_ = 64f;
                                                                } else {
                                                                    if _e1729_ {
                                                                        phi_5133_ = true;
                                                                    } else {
                                                                        phi_5133_ = (_e1728_ == 0u);
                                                                    }
                                                                    let _e1734_ = phi_5133_;
                                                                    phi_5139_ = bitcast<f32>(select(_e1727_, 0u, _e1734_));
                                                                }
                                                                let _e1738_ = phi_5139_;
                                                                phi_5140_ = _e1738_;
                                                            }
                                                            let _e1740_ = phi_5140_;
                                                            phi_5141_ = _e1740_;
                                                        }
                                                        let _e1750_ = phi_5141_;
                                                        let _e1753_ = ((_e946_ * _e1726_) + (_e977_ * _e1750_));
                                                        let _e1755_ = select(-5f, _e1753_, (_e1753_ >= -5f));
                                                        let _e1757_ = select(5f, _e1755_, (_e1755_ <= 5f));
                                                        let _e1759_ = bitcast<u32>((_e1757_ + 12582912f));
                                                        let _e1763_ = (_e1757_ - f32((bitcast<i32>(_e1759_) - 1262485504i)));
                                                        let _e1779_ = (_e884_ * (bitcast<f32>(((_e1759_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1763_)) * _e1763_)) * _e1763_)) * _e1763_)) * _e1763_))));
                                                        let _e1780_ = bitcast<u32>(_e1779_);
                                                        let _e1781_ = (_e1780_ & 2139095040u);
                                                        let _e1782_ = (_e1781_ == 2139095040u);
                                                        if _e1782_ {
                                                            if ((_e1780_ & 2147483647u) > 2139095040u) {
                                                                phi_5249_ = 0.00001f;
                                                            } else {
                                                                if ((_e1780_ & 2147483648u) == 0u) {
                                                                    phi_5248_ = 64f;
                                                                } else {
                                                                    phi_5248_ = 0.00001f;
                                                                }
                                                                let _e1799_ = phi_5248_;
                                                                phi_5249_ = _e1799_;
                                                            }
                                                            let _e1801_ = phi_5249_;
                                                            phi_5308_ = _e1801_;
                                                        } else {
                                                            if (_e1779_ < 0.00001f) {
                                                                phi_5307_ = 0.00001f;
                                                            } else {
                                                                if (_e1779_ > 64f) {
                                                                    phi_5306_ = 64f;
                                                                } else {
                                                                    if _e1782_ {
                                                                        phi_5300_ = true;
                                                                    } else {
                                                                        phi_5300_ = (_e1781_ == 0u);
                                                                    }
                                                                    let _e1787_ = phi_5300_;
                                                                    phi_5306_ = bitcast<f32>(select(_e1780_, 0u, _e1787_));
                                                                }
                                                                let _e1791_ = phi_5306_;
                                                                phi_5307_ = _e1791_;
                                                            }
                                                            let _e1793_ = phi_5307_;
                                                            phi_5308_ = _e1793_;
                                                        }
                                                        let _e1803_ = phi_5308_;
                                                        let _e1807_ = (_e915_ + (_e1008_ * select(0f, _e1726_, (_e1726_ > 0f))));
                                                        let _e1808_ = bitcast<u32>(_e1807_);
                                                        let _e1809_ = (_e1808_ & 2139095040u);
                                                        let _e1810_ = (_e1809_ == 2139095040u);
                                                        if _e1810_ {
                                                            if ((_e1808_ & 2147483647u) > 2139095040u) {
                                                                phi_5385_ = 0f;
                                                            } else {
                                                                if ((_e1808_ & 2147483648u) == 0u) {
                                                                    phi_5384_ = 64f;
                                                                } else {
                                                                    phi_5384_ = 0f;
                                                                }
                                                                let _e1827_ = phi_5384_;
                                                                phi_5385_ = _e1827_;
                                                            }
                                                            let _e1829_ = phi_5385_;
                                                            phi_5444_ = _e1829_;
                                                        } else {
                                                            if (_e1807_ < 0f) {
                                                                phi_5443_ = 0f;
                                                            } else {
                                                                if (_e1807_ > 64f) {
                                                                    phi_5442_ = 64f;
                                                                } else {
                                                                    if _e1810_ {
                                                                        phi_5436_ = true;
                                                                    } else {
                                                                        phi_5436_ = (_e1809_ == 0u);
                                                                    }
                                                                    let _e1815_ = phi_5436_;
                                                                    phi_5442_ = bitcast<f32>(select(_e1808_, 0u, _e1815_));
                                                                }
                                                                let _e1819_ = phi_5442_;
                                                                phi_5443_ = _e1819_;
                                                            }
                                                            let _e1821_ = phi_5443_;
                                                            phi_5444_ = _e1821_;
                                                        }
                                                        let _e1831_ = phi_5444_;
                                                        let _e1834_ = (1f + (_e1803_ * (_e1803_ + _e1831_)));
                                                        let _e1837_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1834_)));
                                                        let _e1841_ = (_e1837_ + (_e1837_ * (1f - (_e1834_ * _e1837_))));
                                                        let _e1845_ = (_e1841_ + (_e1841_ * (1f - (_e1834_ * _e1841_))));
                                                        let _e1846_ = (_e1803_ * _e1845_);
                                                        let _e1847_ = (_e1803_ * _e1846_);
                                                        if _e291_ {
                                                            let _e1848_ = (_e1846_ + _e1846_);
                                                            let _e1849_ = (_e1847_ + _e1847_);
                                                            phi_5474_ = type_24_(((_e1845_ + _e1845_) - 1f), -(_e1848_), _e1848_, (1f - _e1849_), (_e1848_ * _e1030_), (_e1849_ * _e1030_));
                                                        } else {
                                                            phi_5474_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1858_ = phi_5474_;
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_5485_ = _e824_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5485_ = _e824_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5485_ = _e824_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5485_ = _e824_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1865_ = phi_5485_;
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_5496_ = _e831_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5496_ = _e831_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5496_ = _e831_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5496_ = _e831_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1872_ = phi_5496_;
                                                        if _e1231_ {
                                                        } else {
                                                            let _e1874_ = (_e1229_ & 127u);
                                                            if (_e1874_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1874_] = _e1858_.member;
                                                            let _e1879_ = (128u + _e1874_);
                                                            if (_e1879_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1879_] = _e1858_.member_1_;
                                                            let _e1883_ = (256u + _e1874_);
                                                            if (_e1883_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1883_] = _e1858_.member_2_;
                                                            let _e1887_ = (384u + _e1874_);
                                                            if (_e1887_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1887_] = _e1858_.member_3_;
                                                            let _e1891_ = (512u + _e1874_);
                                                            if (_e1891_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1891_] = _e1858_.member_4_;
                                                            let _e1895_ = (640u + _e1874_);
                                                            if (_e1895_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1895_] = _e1858_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        if _e1231_ {
                                                            let _e1898_ = (_e1229_ & 127u);
                                                            if (_e1898_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e1901_ = scan_scratch[_e1898_];
                                                            let _e1902_ = (128u + _e1898_);
                                                            if (_e1902_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e1905_ = scan_scratch[_e1902_];
                                                            let _e1906_ = (256u + _e1898_);
                                                            if (_e1906_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e1909_ = scan_scratch[_e1906_];
                                                            let _e1910_ = (384u + _e1898_);
                                                            if (_e1910_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e1913_ = scan_scratch[_e1910_];
                                                            let _e1914_ = (512u + _e1898_);
                                                            if (_e1914_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e1917_ = scan_scratch[_e1914_];
                                                            let _e1918_ = (640u + _e1898_);
                                                            if (_e1918_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e1921_ = scan_scratch[_e1918_];
                                                            phi_5642_ = type_24_(((_e1858_.member * _e1901_) + (_e1858_.member_1_ * _e1909_)), ((_e1858_.member * _e1905_) + (_e1858_.member_1_ * _e1913_)), ((_e1858_.member_2_ * _e1901_) + (_e1858_.member_3_ * _e1909_)), ((_e1858_.member_2_ * _e1905_) + (_e1858_.member_3_ * _e1913_)), (((_e1858_.member * _e1917_) + (_e1858_.member_1_ * _e1921_)) + _e1858_.member_4_), (((_e1858_.member_2_ * _e1917_) + (_e1858_.member_3_ * _e1921_)) + _e1858_.member_5_));
                                                            phi_5643_ = type_24_(_e1901_, _e1905_, _e1909_, _e1913_, _e1917_, _e1921_);
                                                        } else {
                                                            phi_5642_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            phi_5643_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1951_ = phi_5642_;
                                                        let _e1953_ = phi_5643_;
                                                        workgroupBarrier();
                                                        if _e1231_ {
                                                            let _e1954_ = (_e1229_ & 127u);
                                                            if (_e1954_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1954_] = _e1951_.member;
                                                            let _e1959_ = (128u + _e1954_);
                                                            if (_e1959_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1959_] = _e1951_.member_1_;
                                                            let _e1963_ = (256u + _e1954_);
                                                            if (_e1963_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1963_] = _e1951_.member_2_;
                                                            let _e1967_ = (384u + _e1954_);
                                                            if (_e1967_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1967_] = _e1951_.member_3_;
                                                            let _e1971_ = (512u + _e1954_);
                                                            if (_e1971_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1971_] = _e1951_.member_4_;
                                                            let _e1975_ = (640u + _e1954_);
                                                            if (_e1975_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1975_] = _e1951_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        if _e1336_ {
                                                            let _e1978_ = (_e1227_ & 127u);
                                                            if (_e1978_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e1981_ = scan_scratch[_e1978_];
                                                            let _e1982_ = (128u + _e1978_);
                                                            if (_e1982_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e1985_ = scan_scratch[_e1982_];
                                                            let _e1986_ = (256u + _e1978_);
                                                            if (_e1986_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e1989_ = scan_scratch[_e1986_];
                                                            let _e1990_ = (384u + _e1978_);
                                                            if (_e1990_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e1993_ = scan_scratch[_e1990_];
                                                            let _e1994_ = (512u + _e1978_);
                                                            if (_e1994_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e1997_ = scan_scratch[_e1994_];
                                                            let _e1998_ = (640u + _e1978_);
                                                            if (_e1998_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e2001_ = scan_scratch[_e1998_];
                                                            phi_5749_ = type_24_(_e1981_, _e1985_, _e1989_, _e1993_, _e1997_, _e2001_);
                                                        } else {
                                                            phi_5749_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e2004_ = phi_5749_;
                                                        phi_5751_ = 1u;
                                                        phi_5754_ = _e2004_;
                                                        loop {
                                                            let _e2006_ = phi_5751_;
                                                            let _e2008_ = phi_5754_;
                                                            let _e2009_ = (_e2006_ < 128u);
                                                            if _e2009_ {
                                                                if _e1336_ {
                                                                    let _e2010_ = (_e1227_ >= _e2006_);
                                                                    if _e2010_ {
                                                                        let _e2012_ = ((_e1227_ - _e2006_) & 127u);
                                                                        if (_e2012_ < 1024u) {
                                                                        } else {
                                                                            phi_19424_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2015_ = scan_scratch[_e2012_];
                                                                        let _e2016_ = (128u + _e2012_);
                                                                        if (_e2016_ < 1024u) {
                                                                        } else {
                                                                            phi_19424_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2019_ = scan_scratch[_e2016_];
                                                                        let _e2020_ = (256u + _e2012_);
                                                                        if (_e2020_ < 1024u) {
                                                                        } else {
                                                                            phi_19424_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2023_ = scan_scratch[_e2020_];
                                                                        let _e2024_ = (384u + _e2012_);
                                                                        if (_e2024_ < 1024u) {
                                                                        } else {
                                                                            phi_19424_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2027_ = scan_scratch[_e2024_];
                                                                        let _e2028_ = (512u + _e2012_);
                                                                        if (_e2028_ < 1024u) {
                                                                        } else {
                                                                            phi_19424_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2031_ = scan_scratch[_e2028_];
                                                                        let _e2032_ = (640u + _e2012_);
                                                                        if (_e2032_ < 1024u) {
                                                                        } else {
                                                                            phi_19424_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2035_ = scan_scratch[_e2032_];
                                                                        phi_5854_ = type_24_(((_e2008_.member * _e2015_) + (_e2008_.member_1_ * _e2023_)), ((_e2008_.member * _e2019_) + (_e2008_.member_1_ * _e2027_)), ((_e2008_.member_2_ * _e2015_) + (_e2008_.member_3_ * _e2023_)), ((_e2008_.member_2_ * _e2019_) + (_e2008_.member_3_ * _e2027_)), (((_e2008_.member * _e2031_) + (_e2008_.member_1_ * _e2035_)) + _e2008_.member_4_), (((_e2008_.member_2_ * _e2031_) + (_e2008_.member_3_ * _e2035_)) + _e2008_.member_5_));
                                                                    } else {
                                                                        phi_5854_ = type_24_();
                                                                    }
                                                                    let _e2064_ = phi_5854_;
                                                                    phi_5856_ = _e2064_;
                                                                    phi_5857_ = select(true, false, _e2010_);
                                                                } else {
                                                                    phi_5856_ = type_24_();
                                                                    phi_5857_ = true;
                                                                }
                                                                let _e2067_ = phi_5856_;
                                                                let _e2069_ = phi_5857_;
                                                                if _e2069_ {
                                                                    phi_5861_ = _e2008_;
                                                                } else {
                                                                    phi_5861_ = _e2067_;
                                                                }
                                                                let _e2071_ = phi_5861_;
                                                                workgroupBarrier();
                                                                if _e1336_ {
                                                                    let _e2072_ = (_e1227_ & 127u);
                                                                    if (_e2072_ < 1024u) {
                                                                    } else {
                                                                        phi_19424_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2072_] = _e2071_.member;
                                                                    let _e2077_ = (128u + _e2072_);
                                                                    if (_e2077_ < 1024u) {
                                                                    } else {
                                                                        phi_19424_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2077_] = _e2071_.member_1_;
                                                                    let _e2081_ = (256u + _e2072_);
                                                                    if (_e2081_ < 1024u) {
                                                                    } else {
                                                                        phi_19424_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2081_] = _e2071_.member_2_;
                                                                    let _e2085_ = (384u + _e2072_);
                                                                    if (_e2085_ < 1024u) {
                                                                    } else {
                                                                        phi_19424_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2085_] = _e2071_.member_3_;
                                                                    let _e2089_ = (512u + _e2072_);
                                                                    if (_e2089_ < 1024u) {
                                                                    } else {
                                                                        phi_19424_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2089_] = _e2071_.member_4_;
                                                                    let _e2093_ = (640u + _e2072_);
                                                                    if (_e2093_ < 1024u) {
                                                                    } else {
                                                                        phi_19424_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2093_] = _e2071_.member_5_;
                                                                    phi_5914_ = _e2071_;
                                                                } else {
                                                                    phi_5914_ = _e2008_;
                                                                }
                                                                let _e2097_ = phi_5914_;
                                                                workgroupBarrier();
                                                                phi_5752_ = (_e2006_ << bitcast<u32>(1i));
                                                                phi_5755_ = _e2097_;
                                                            } else {
                                                                phi_5752_ = u32();
                                                                phi_5755_ = type_24_();
                                                            }
                                                            let _e2101_ = phi_5752_;
                                                            let _e2103_ = phi_5755_;
                                                            phi_5751_ = _e2101_;
                                                            phi_5754_ = _e2103_;
                                                            phi_19424_ = _e1465_;
                                                            if !(_e2009_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e2106_ = phi_19424_;
                                                        phi_19578_ = _e2106_;
                                                        if _e2106_ {
                                                            break;
                                                        }
                                                        if _e1466_ {
                                                            phi_5978_ = array<f32, 2>(_e1865_, _e1872_);
                                                        } else {
                                                            let _e2108_ = ((_e1229_ - 1u) & 127u);
                                                            if (_e2108_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e2111_ = scan_scratch[_e2108_];
                                                            let _e2112_ = (128u + _e2108_);
                                                            if (_e2112_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e2115_ = scan_scratch[_e2112_];
                                                            let _e2116_ = (256u + _e2108_);
                                                            if (_e2116_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e2119_ = scan_scratch[_e2116_];
                                                            let _e2120_ = (384u + _e2108_);
                                                            if (_e2120_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e2123_ = scan_scratch[_e2120_];
                                                            let _e2124_ = (512u + _e2108_);
                                                            if (_e2124_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e2127_ = scan_scratch[_e2124_];
                                                            let _e2128_ = (640u + _e2108_);
                                                            if (_e2128_ < 1024u) {
                                                            } else {
                                                                phi_19578_ = true;
                                                                break;
                                                            }
                                                            let _e2131_ = scan_scratch[_e2128_];
                                                            phi_5978_ = array<f32, 2>((((_e2111_ * _e1865_) + (_e2115_ * _e1872_)) + _e2127_), (((_e2119_ * _e1865_) + (_e2123_ * _e1872_)) + _e2131_));
                                                        }
                                                        let _e2142_ = phi_5978_;
                                                        if _e1231_ {
                                                            phi_6001_ = array<f32, 2>((((_e1953_.member * _e2142_[0]) + (_e1953_.member_1_ * _e2142_[1])) + _e1953_.member_4_), (((_e1953_.member_2_ * _e2142_[0]) + (_e1953_.member_3_ * _e2142_[1])) + _e1953_.member_5_));
                                                        } else {
                                                            phi_6001_ = _e2142_;
                                                        }
                                                        let _e2161_ = phi_6001_;
                                                        workgroupBarrier();
                                                        if _e1522_ {
                                                            phi_6060_ = 0u;
                                                        } else {
                                                            if (_e297_ <= 256u) {
                                                                phi_6059_ = (_e297_ - 1u);
                                                            } else {
                                                                phi_6059_ = 255u;
                                                            }
                                                            let _e2165_ = phi_6059_;
                                                            phi_6060_ = _e2165_;
                                                        }
                                                        let _e2167_ = phi_6060_;
                                                        if _e1522_ {
                                                            if (_e1227_ == 0u) {
                                                                scan_scratch[0] = _e1865_;
                                                                scan_scratch[1] = _e1872_;
                                                            }
                                                        } else {
                                                            if (_e1227_ == _e2167_) {
                                                                let _e2185_ = bitcast<u32>((((_e1858_.member * _e2161_[0]) + (_e1858_.member_1_ * _e2161_[1])) + _e1858_.member_4_));
                                                                let _e2186_ = (_e2185_ & 2139095040u);
                                                                if (_e2186_ == 2139095040u) {
                                                                    phi_6103_ = true;
                                                                } else {
                                                                    phi_6103_ = (_e2186_ == 0u);
                                                                }
                                                                let _e2190_ = phi_6103_;
                                                                scan_scratch[0] = bitcast<f32>(select(_e2185_, 0u, _e2190_));
                                                                let _e2194_ = bitcast<u32>((((_e1858_.member_2_ * _e2161_[0]) + (_e1858_.member_3_ * _e2161_[1])) + _e1858_.member_5_));
                                                                let _e2195_ = (_e2194_ & 2139095040u);
                                                                if (_e2195_ == 2139095040u) {
                                                                    phi_6120_ = true;
                                                                } else {
                                                                    phi_6120_ = (_e2195_ == 0u);
                                                                }
                                                                let _e2199_ = phi_6120_;
                                                                scan_scratch[1] = bitcast<f32>(select(_e2194_, 0u, _e2199_));
                                                            }
                                                        }
                                                        workgroupBarrier();
                                                        workgroupBarrier();
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_6142_ = vec4<f32>(_e2161_[0], _e845_.y, _e845_.z, _e845_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6142_ = vec4<f32>(_e845_.x, _e2161_[0], _e845_.z, _e845_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6142_ = vec4<f32>(_e845_.x, _e845_.y, _e2161_[0], _e845_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6142_ = vec4<f32>(_e845_.x, _e845_.y, _e845_.z, _e2161_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e2229_ = phi_6142_;
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_6154_ = vec4<f32>(_e2161_[1], _e843_.y, _e843_.z, _e843_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6154_ = vec4<f32>(_e843_.x, _e2161_[1], _e843_.z, _e843_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6154_ = vec4<f32>(_e843_.x, _e843_.y, _e2161_[1], _e843_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6154_ = vec4<f32>(_e843_.x, _e843_.y, _e843_.z, _e2161_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e2253_ = phi_6154_;
                                                        if _e291_ {
                                                            let _e2254_ = (_e1030_ - _e2161_[1]);
                                                            let _e2258_ = bitcast<u32>(((_e1845_ * _e2161_[0]) + (_e1846_ * _e2254_)));
                                                            let _e2259_ = (_e2258_ & 2139095040u);
                                                            if (_e2259_ == 2139095040u) {
                                                                phi_6174_ = true;
                                                            } else {
                                                                phi_6174_ = (_e2259_ == 0u);
                                                            }
                                                            let _e2263_ = phi_6174_;
                                                            let _e2265_ = bitcast<f32>(select(_e2258_, 0u, _e2263_));
                                                            switch bitcast<i32>(_e853_) {
                                                                case 0: {
                                                                    phi_6190_ = vec4<f32>(_e2265_, _e835_.y, _e835_.z, _e835_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6190_ = vec4<f32>(_e835_.x, _e2265_, _e835_.z, _e835_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6190_ = vec4<f32>(_e835_.x, _e835_.y, _e2265_, _e835_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6190_ = vec4<f32>(_e835_.x, _e835_.y, _e835_.z, _e2265_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2288_ = phi_6190_;
                                                            let _e2293_ = bitcast<u32>(((_e2161_[1] + (_e1846_ * _e2161_[0])) + (_e1847_ * _e2254_)));
                                                            let _e2294_ = (_e2293_ & 2139095040u);
                                                            if (_e2294_ == 2139095040u) {
                                                                phi_6207_ = true;
                                                            } else {
                                                                phi_6207_ = (_e2294_ == 0u);
                                                            }
                                                            let _e2298_ = phi_6207_;
                                                            let _e2300_ = bitcast<f32>(select(_e2293_, 0u, _e2298_));
                                                            switch bitcast<i32>(_e853_) {
                                                                case 0: {
                                                                    phi_6223_ = vec4<f32>(_e2300_, _e837_.y, _e837_.z, _e837_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6223_ = vec4<f32>(_e837_.x, _e2300_, _e837_.z, _e837_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6223_ = vec4<f32>(_e837_.x, _e837_.y, _e2300_, _e837_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6223_ = vec4<f32>(_e837_.x, _e837_.y, _e837_.z, _e2300_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2323_ = phi_6223_;
                                                            phi_6224_ = _e2288_;
                                                            phi_6225_ = _e2323_;
                                                        } else {
                                                            phi_6224_ = _e835_;
                                                            phi_6225_ = _e837_;
                                                        }
                                                        let _e2325_ = phi_6224_;
                                                        let _e2327_ = phi_6225_;
                                                        phi_19547_ = _e2106_;
                                                        phi_6226_ = _e2325_;
                                                        phi_6227_ = _e2327_;
                                                        phi_6228_ = _e2253_;
                                                        phi_6229_ = _e2229_;
                                                    }
                                                    let _e2329_ = phi_19547_;
                                                    let _e2331_ = phi_6226_;
                                                    let _e2333_ = phi_6227_;
                                                    let _e2335_ = phi_6228_;
                                                    let _e2337_ = phi_6229_;
                                                    phi_19546_ = _e2329_;
                                                    phi_6230_ = _e2331_;
                                                    phi_6231_ = _e2333_;
                                                    phi_6232_ = _e1686_;
                                                    phi_6233_ = _e1688_;
                                                    phi_6234_ = _e2335_;
                                                    phi_6235_ = _e2337_;
                                                    phi_6236_ = _e1614_;
                                                    phi_6237_ = _e1590_;
                                                }
                                                let _e2339_ = phi_19546_;
                                                let _e2341_ = phi_6230_;
                                                let _e2343_ = phi_6231_;
                                                let _e2345_ = phi_6232_;
                                                let _e2347_ = phi_6233_;
                                                let _e2349_ = phi_6234_;
                                                let _e2351_ = phi_6235_;
                                                let _e2353_ = phi_6236_;
                                                let _e2355_ = phi_6237_;
                                                phi_19545_ = _e2339_;
                                                phi_6238_ = _e2341_;
                                                phi_6239_ = _e2343_;
                                                phi_6240_ = _e2345_;
                                                phi_6241_ = _e2347_;
                                                phi_6242_ = _e2349_;
                                                phi_6243_ = _e2351_;
                                                phi_6244_ = _e2353_;
                                                phi_6245_ = _e2355_;
                                                phi_6246_ = _e1041_;
                                            } else {
                                                phi_19545_ = _e833_;
                                                phi_6238_ = vec4<f32>();
                                                phi_6239_ = vec4<f32>();
                                                phi_6240_ = vec4<f32>();
                                                phi_6241_ = vec4<f32>();
                                                phi_6242_ = vec4<f32>();
                                                phi_6243_ = vec4<f32>();
                                                phi_6244_ = vec4<f32>();
                                                phi_6245_ = vec4<f32>();
                                                phi_6246_ = true;
                                            }
                                            let _e2357_ = phi_19545_;
                                            let _e2359_ = phi_6238_;
                                            let _e2361_ = phi_6239_;
                                            let _e2363_ = phi_6240_;
                                            let _e2365_ = phi_6241_;
                                            let _e2367_ = phi_6242_;
                                            let _e2369_ = phi_6243_;
                                            let _e2371_ = phi_6244_;
                                            let _e2373_ = phi_6245_;
                                            let _e2375_ = phi_6246_;
                                            if _e2375_ {
                                                let _e2378_ = (1f + (_e884_ * (_e884_ + _e915_)));
                                                let _e2381_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2378_)));
                                                let _e2385_ = (_e2381_ + (_e2381_ * (1f - (_e2378_ * _e2381_))));
                                                let _e2389_ = (_e2385_ + (_e2385_ * (1f - (_e2378_ * _e2385_))));
                                                let _e2390_ = (_e884_ * _e2389_);
                                                let _e2391_ = (_e884_ * _e2390_);
                                                if _e134_ {
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6279_ = _e810_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6279_ = _e810_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6279_ = _e810_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6279_ = _e810_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2864_ = phi_6279_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6290_ = _e817_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6290_ = _e817_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6290_ = _e817_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6290_ = _e817_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2871_ = phi_6290_;
                                                    let _e2873_ = (_e108_ & 255u);
                                                    let _e2874_ = (_e2390_ + _e2390_);
                                                    let _e2875_ = (_e2391_ + _e2391_);
                                                    let _e2877_ = ((_e2389_ + _e2389_) - 1f);
                                                    let _e2878_ = -(_e2874_);
                                                    let _e2879_ = (1f - _e2875_);
                                                    if _e291_ {
                                                        phi_6303_ = (_e2874_ * _e1017_);
                                                    } else {
                                                        phi_6303_ = 0f;
                                                    }
                                                    let _e2882_ = phi_6303_;
                                                    if _e291_ {
                                                        phi_6308_ = (_e2875_ * _e1017_);
                                                    } else {
                                                        phi_6308_ = 0f;
                                                    }
                                                    let _e2885_ = phi_6308_;
                                                    let _e2886_ = (_e2873_ == 0u);
                                                    if _e2886_ {
                                                        if (_e297_ > 0u) {
                                                            phi_6325_ = (_e2885_ + ((_e2874_ * _e2864_) + (_e2879_ * _e2871_)));
                                                            phi_6326_ = (_e2882_ + ((_e2877_ * _e2864_) + (_e2878_ * _e2871_)));
                                                        } else {
                                                            phi_6325_ = _e2885_;
                                                            phi_6326_ = _e2882_;
                                                        }
                                                        let _e2897_ = phi_6325_;
                                                        let _e2899_ = phi_6326_;
                                                        phi_6327_ = _e2897_;
                                                        phi_6328_ = _e2899_;
                                                    } else {
                                                        phi_6327_ = _e2885_;
                                                        phi_6328_ = _e2882_;
                                                    }
                                                    let _e2901_ = phi_6327_;
                                                    let _e2903_ = phi_6328_;
                                                    let _e2904_ = (_e2873_ < 1024u);
                                                    if _e2904_ {
                                                    } else {
                                                        phi_19578_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2873_] = _e2903_;
                                                    let _e2906_ = (256u + _e2873_);
                                                    let _e2907_ = (_e2906_ < 1024u);
                                                    if _e2907_ {
                                                    } else {
                                                        phi_19578_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2906_] = _e2901_;
                                                    workgroupBarrier();
                                                    phi_6343_ = _e2879_;
                                                    phi_6346_ = _e2874_;
                                                    phi_6348_ = _e2878_;
                                                    phi_6350_ = _e2877_;
                                                    phi_6352_ = 1u;
                                                    phi_6354_ = _e2901_;
                                                    phi_6356_ = _e2903_;
                                                    loop {
                                                        let _e2910_ = phi_6343_;
                                                        let _e2912_ = phi_6346_;
                                                        let _e2914_ = phi_6348_;
                                                        let _e2916_ = phi_6350_;
                                                        let _e2918_ = phi_6352_;
                                                        let _e2920_ = phi_6354_;
                                                        let _e2922_ = phi_6356_;
                                                        let _e2923_ = (_e2918_ < 256u);
                                                        if _e2923_ {
                                                            if (_e2873_ >= _e2918_) {
                                                                let _e2926_ = ((_e2873_ - _e2918_) & 255u);
                                                                if (_e2926_ < 1024u) {
                                                                } else {
                                                                    phi_19568_ = true;
                                                                    break;
                                                                }
                                                                let _e2929_ = scan_scratch[_e2926_];
                                                                let _e2930_ = (256u + _e2926_);
                                                                if (_e2930_ < 1024u) {
                                                                } else {
                                                                    phi_19568_ = true;
                                                                    break;
                                                                }
                                                                let _e2933_ = scan_scratch[_e2930_];
                                                                phi_6393_ = (((_e2912_ * _e2929_) + (_e2910_ * _e2933_)) + _e2920_);
                                                                phi_6394_ = (((_e2916_ * _e2929_) + (_e2914_ * _e2933_)) + _e2922_);
                                                            } else {
                                                                phi_6393_ = _e2920_;
                                                                phi_6394_ = _e2922_;
                                                            }
                                                            let _e2943_ = phi_6393_;
                                                            let _e2945_ = phi_6394_;
                                                            workgroupBarrier();
                                                            if _e2904_ {
                                                            } else {
                                                                phi_19568_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2873_] = _e2945_;
                                                            if _e2907_ {
                                                            } else {
                                                                phi_19568_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2906_] = _e2943_;
                                                            let _e2949_ = (_e2916_ + _e2910_);
                                                            workgroupBarrier();
                                                            phi_6344_ = ((_e2912_ * _e2914_) + (_e2910_ * _e2910_));
                                                            phi_6347_ = (_e2912_ * _e2949_);
                                                            phi_6349_ = (_e2914_ * _e2949_);
                                                            phi_6351_ = ((_e2916_ * _e2916_) + (_e2914_ * _e2912_));
                                                            phi_6353_ = (_e2918_ << bitcast<u32>(1i));
                                                            phi_6355_ = _e2943_;
                                                            phi_6357_ = _e2945_;
                                                        } else {
                                                            phi_6344_ = f32();
                                                            phi_6347_ = f32();
                                                            phi_6349_ = f32();
                                                            phi_6351_ = f32();
                                                            phi_6353_ = u32();
                                                            phi_6355_ = f32();
                                                            phi_6357_ = f32();
                                                        }
                                                        let _e2958_ = phi_6344_;
                                                        let _e2960_ = phi_6347_;
                                                        let _e2962_ = phi_6349_;
                                                        let _e2964_ = phi_6351_;
                                                        let _e2966_ = phi_6353_;
                                                        let _e2968_ = phi_6355_;
                                                        let _e2970_ = phi_6357_;
                                                        phi_6343_ = _e2958_;
                                                        phi_6346_ = _e2960_;
                                                        phi_6348_ = _e2962_;
                                                        phi_6350_ = _e2964_;
                                                        phi_6352_ = _e2966_;
                                                        phi_6354_ = _e2968_;
                                                        phi_6356_ = _e2970_;
                                                        phi_19568_ = _e2357_;
                                                        if !(_e2923_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2973_ = phi_19568_;
                                                    phi_19578_ = _e2973_;
                                                    if _e2973_ {
                                                        break;
                                                    }
                                                    if _e2886_ {
                                                        phi_6443_ = array<f32, 2>(_e2864_, _e2871_);
                                                    } else {
                                                        let _e2975_ = ((_e2873_ - 1u) & 255u);
                                                        if (_e2975_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e2978_ = scan_scratch[_e2975_];
                                                        let _e2979_ = (256u + _e2975_);
                                                        if (_e2979_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e2982_ = scan_scratch[_e2979_];
                                                        phi_6443_ = array<f32, 2>(_e2978_, _e2982_);
                                                    }
                                                    let _e2985_ = phi_6443_;
                                                    if (_e297_ > 0u) {
                                                        if (_e297_ <= 256u) {
                                                            phi_6453_ = (_e297_ - 1u);
                                                        } else {
                                                            phi_6453_ = 255u;
                                                        }
                                                        let _e2990_ = phi_6453_;
                                                        if (_e2990_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        if ((256u + _e2990_) < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6500_ = vec4<f32>(_e2985_[0], _e849_.y, _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6500_ = vec4<f32>(_e849_.x, _e2985_[0], _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6500_ = vec4<f32>(_e849_.x, _e849_.y, _e2985_[0], _e849_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6500_ = vec4<f32>(_e849_.x, _e849_.y, _e849_.z, _e2985_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e3017_ = phi_6500_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6512_ = vec4<f32>(_e2985_[1], _e847_.y, _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6512_ = vec4<f32>(_e847_.x, _e2985_[1], _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6512_ = vec4<f32>(_e847_.x, _e847_.y, _e2985_[1], _e847_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6512_ = vec4<f32>(_e847_.x, _e847_.y, _e847_.z, _e2985_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e3041_ = phi_6512_;
                                                    if _e291_ {
                                                        let _e3042_ = (_e1017_ - _e2985_[1]);
                                                        let _e3046_ = bitcast<u32>(((_e2389_ * _e2985_[0]) + (_e2390_ * _e3042_)));
                                                        let _e3047_ = (_e3046_ & 2139095040u);
                                                        if (_e3047_ == 2139095040u) {
                                                            phi_6532_ = true;
                                                        } else {
                                                            phi_6532_ = (_e3047_ == 0u);
                                                        }
                                                        let _e3051_ = phi_6532_;
                                                        let _e3053_ = bitcast<f32>(select(_e3046_, 0u, _e3051_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_6548_ = vec4<f32>(_e3053_, _e839_.y, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6548_ = vec4<f32>(_e839_.x, _e3053_, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6548_ = vec4<f32>(_e839_.x, _e839_.y, _e3053_, _e839_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6548_ = vec4<f32>(_e839_.x, _e839_.y, _e839_.z, _e3053_);
                                                                break;
                                                            }
                                                        }
                                                        let _e3076_ = phi_6548_;
                                                        let _e3081_ = bitcast<u32>(((_e2985_[1] + (_e2390_ * _e2985_[0])) + (_e2391_ * _e3042_)));
                                                        let _e3082_ = (_e3081_ & 2139095040u);
                                                        if (_e3082_ == 2139095040u) {
                                                            phi_6565_ = true;
                                                        } else {
                                                            phi_6565_ = (_e3082_ == 0u);
                                                        }
                                                        let _e3086_ = phi_6565_;
                                                        let _e3088_ = bitcast<f32>(select(_e3081_, 0u, _e3086_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_6581_ = vec4<f32>(_e3088_, _e841_.y, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6581_ = vec4<f32>(_e841_.x, _e3088_, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6581_ = vec4<f32>(_e841_.x, _e841_.y, _e3088_, _e841_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6581_ = vec4<f32>(_e841_.x, _e841_.y, _e841_.z, _e3088_);
                                                                break;
                                                            }
                                                        }
                                                        let _e3111_ = phi_6581_;
                                                        phi_6582_ = _e3076_;
                                                        phi_6583_ = _e3111_;
                                                    } else {
                                                        phi_6582_ = _e839_;
                                                        phi_6583_ = _e841_;
                                                    }
                                                    let _e3113_ = phi_6582_;
                                                    let _e3115_ = phi_6583_;
                                                    phi_19581_ = _e2973_;
                                                    phi_7148_ = _e835_;
                                                    phi_7149_ = _e837_;
                                                    phi_7150_ = _e3113_;
                                                    phi_7151_ = _e3115_;
                                                    phi_7152_ = _e843_;
                                                    phi_7153_ = _e845_;
                                                    phi_7154_ = _e3041_;
                                                    phi_7155_ = _e3017_;
                                                } else {
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6594_ = _e810_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6594_ = _e810_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6594_ = _e810_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6594_ = _e810_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2398_ = phi_6594_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6605_ = _e817_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6605_ = _e817_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6605_ = _e817_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6605_ = _e817_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2405_ = phi_6605_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6617_ = _e824_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6617_ = _e824_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6617_ = _e824_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6617_ = _e824_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2413_ = phi_6617_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6628_ = _e831_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6628_ = _e831_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6628_ = _e831_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6628_ = _e831_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2420_ = phi_6628_;
                                                    let _e2422_ = (_e108_ & 255u);
                                                    let _e2423_ = (_e2390_ + _e2390_);
                                                    let _e2424_ = (_e2391_ + _e2391_);
                                                    let _e2426_ = ((_e2389_ + _e2389_) - 1f);
                                                    let _e2427_ = -(_e2423_);
                                                    let _e2428_ = (1f - _e2424_);
                                                    if _e291_ {
                                                        phi_6641_ = (_e2423_ * _e1017_);
                                                    } else {
                                                        phi_6641_ = 0f;
                                                    }
                                                    let _e2431_ = phi_6641_;
                                                    if _e291_ {
                                                        phi_6646_ = (_e2424_ * _e1017_);
                                                    } else {
                                                        phi_6646_ = 0f;
                                                    }
                                                    let _e2434_ = phi_6646_;
                                                    if _e291_ {
                                                        phi_6651_ = (_e2423_ * _e1030_);
                                                    } else {
                                                        phi_6651_ = 0f;
                                                    }
                                                    let _e2437_ = phi_6651_;
                                                    if _e291_ {
                                                        phi_6656_ = (_e2424_ * _e1030_);
                                                    } else {
                                                        phi_6656_ = 0f;
                                                    }
                                                    let _e2440_ = phi_6656_;
                                                    let _e2441_ = (_e2422_ == 0u);
                                                    if _e2441_ {
                                                        if (_e297_ > 0u) {
                                                            phi_6681_ = (_e2440_ + ((_e2423_ * _e2413_) + (_e2428_ * _e2420_)));
                                                            phi_6682_ = (_e2437_ + ((_e2426_ * _e2413_) + (_e2427_ * _e2420_)));
                                                            phi_6683_ = (_e2434_ + ((_e2423_ * _e2398_) + (_e2428_ * _e2405_)));
                                                            phi_6684_ = (_e2431_ + ((_e2426_ * _e2398_) + (_e2427_ * _e2405_)));
                                                        } else {
                                                            phi_6681_ = _e2440_;
                                                            phi_6682_ = _e2437_;
                                                            phi_6683_ = _e2434_;
                                                            phi_6684_ = _e2431_;
                                                        }
                                                        let _e2460_ = phi_6681_;
                                                        let _e2462_ = phi_6682_;
                                                        let _e2464_ = phi_6683_;
                                                        let _e2466_ = phi_6684_;
                                                        phi_6685_ = _e2460_;
                                                        phi_6686_ = _e2462_;
                                                        phi_6687_ = _e2464_;
                                                        phi_6688_ = _e2466_;
                                                    } else {
                                                        phi_6685_ = _e2440_;
                                                        phi_6686_ = _e2437_;
                                                        phi_6687_ = _e2434_;
                                                        phi_6688_ = _e2431_;
                                                    }
                                                    let _e2468_ = phi_6685_;
                                                    let _e2470_ = phi_6686_;
                                                    let _e2472_ = phi_6687_;
                                                    let _e2474_ = phi_6688_;
                                                    let _e2475_ = (_e2422_ < 1024u);
                                                    if _e2475_ {
                                                    } else {
                                                        phi_19578_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2422_] = _e2474_;
                                                    let _e2477_ = (256u + _e2422_);
                                                    let _e2478_ = (_e2477_ < 1024u);
                                                    if _e2478_ {
                                                    } else {
                                                        phi_19578_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2477_] = _e2472_;
                                                    let _e2480_ = (512u + _e2422_);
                                                    let _e2481_ = (_e2480_ < 1024u);
                                                    if _e2481_ {
                                                    } else {
                                                        phi_19578_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2480_] = _e2470_;
                                                    let _e2483_ = (768u + _e2422_);
                                                    let _e2484_ = (_e2483_ < 1024u);
                                                    if _e2484_ {
                                                    } else {
                                                        phi_19578_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2483_] = _e2468_;
                                                    workgroupBarrier();
                                                    phi_6717_ = _e2428_;
                                                    phi_6720_ = _e2423_;
                                                    phi_6722_ = _e2427_;
                                                    phi_6724_ = _e2426_;
                                                    phi_6726_ = 1u;
                                                    phi_6728_ = _e2468_;
                                                    phi_6730_ = _e2470_;
                                                    phi_6732_ = _e2472_;
                                                    phi_6734_ = _e2474_;
                                                    loop {
                                                        let _e2487_ = phi_6717_;
                                                        let _e2489_ = phi_6720_;
                                                        let _e2491_ = phi_6722_;
                                                        let _e2493_ = phi_6724_;
                                                        let _e2495_ = phi_6726_;
                                                        let _e2497_ = phi_6728_;
                                                        let _e2499_ = phi_6730_;
                                                        let _e2501_ = phi_6732_;
                                                        let _e2503_ = phi_6734_;
                                                        let _e2504_ = (_e2495_ < 256u);
                                                        if _e2504_ {
                                                            if (_e2422_ >= _e2495_) {
                                                                let _e2507_ = ((_e2422_ - _e2495_) & 255u);
                                                                if (_e2507_ < 1024u) {
                                                                } else {
                                                                    phi_19531_ = true;
                                                                    break;
                                                                }
                                                                let _e2510_ = scan_scratch[_e2507_];
                                                                let _e2511_ = (256u + _e2507_);
                                                                if (_e2511_ < 1024u) {
                                                                } else {
                                                                    phi_19531_ = true;
                                                                    break;
                                                                }
                                                                let _e2514_ = scan_scratch[_e2511_];
                                                                let _e2515_ = (512u + _e2507_);
                                                                if (_e2515_ < 1024u) {
                                                                } else {
                                                                    phi_19531_ = true;
                                                                    break;
                                                                }
                                                                let _e2518_ = scan_scratch[_e2515_];
                                                                let _e2519_ = (768u + _e2507_);
                                                                if (_e2519_ < 1024u) {
                                                                } else {
                                                                    phi_19531_ = true;
                                                                    break;
                                                                }
                                                                let _e2522_ = scan_scratch[_e2519_];
                                                                phi_6795_ = (((_e2489_ * _e2518_) + (_e2487_ * _e2522_)) + _e2497_);
                                                                phi_6796_ = (((_e2493_ * _e2518_) + (_e2491_ * _e2522_)) + _e2499_);
                                                                phi_6797_ = (((_e2489_ * _e2510_) + (_e2487_ * _e2514_)) + _e2501_);
                                                                phi_6798_ = (((_e2493_ * _e2510_) + (_e2491_ * _e2514_)) + _e2503_);
                                                            } else {
                                                                phi_6795_ = _e2497_;
                                                                phi_6796_ = _e2499_;
                                                                phi_6797_ = _e2501_;
                                                                phi_6798_ = _e2503_;
                                                            }
                                                            let _e2540_ = phi_6795_;
                                                            let _e2542_ = phi_6796_;
                                                            let _e2544_ = phi_6797_;
                                                            let _e2546_ = phi_6798_;
                                                            workgroupBarrier();
                                                            if _e2475_ {
                                                            } else {
                                                                phi_19531_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2422_] = _e2546_;
                                                            if _e2478_ {
                                                            } else {
                                                                phi_19531_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2477_] = _e2544_;
                                                            if _e2481_ {
                                                            } else {
                                                                phi_19531_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2480_] = _e2542_;
                                                            if _e2484_ {
                                                            } else {
                                                                phi_19531_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2483_] = _e2540_;
                                                            let _e2550_ = (_e2493_ + _e2487_);
                                                            workgroupBarrier();
                                                            phi_6718_ = ((_e2489_ * _e2491_) + (_e2487_ * _e2487_));
                                                            phi_6721_ = (_e2489_ * _e2550_);
                                                            phi_6723_ = (_e2491_ * _e2550_);
                                                            phi_6725_ = ((_e2493_ * _e2493_) + (_e2491_ * _e2489_));
                                                            phi_6727_ = (_e2495_ << bitcast<u32>(1i));
                                                            phi_6729_ = _e2540_;
                                                            phi_6731_ = _e2542_;
                                                            phi_6733_ = _e2544_;
                                                            phi_6735_ = _e2546_;
                                                        } else {
                                                            phi_6718_ = f32();
                                                            phi_6721_ = f32();
                                                            phi_6723_ = f32();
                                                            phi_6725_ = f32();
                                                            phi_6727_ = u32();
                                                            phi_6729_ = f32();
                                                            phi_6731_ = f32();
                                                            phi_6733_ = f32();
                                                            phi_6735_ = f32();
                                                        }
                                                        let _e2559_ = phi_6718_;
                                                        let _e2561_ = phi_6721_;
                                                        let _e2563_ = phi_6723_;
                                                        let _e2565_ = phi_6725_;
                                                        let _e2567_ = phi_6727_;
                                                        let _e2569_ = phi_6729_;
                                                        let _e2571_ = phi_6731_;
                                                        let _e2573_ = phi_6733_;
                                                        let _e2575_ = phi_6735_;
                                                        phi_6717_ = _e2559_;
                                                        phi_6720_ = _e2561_;
                                                        phi_6722_ = _e2563_;
                                                        phi_6724_ = _e2565_;
                                                        phi_6726_ = _e2567_;
                                                        phi_6728_ = _e2569_;
                                                        phi_6730_ = _e2571_;
                                                        phi_6732_ = _e2573_;
                                                        phi_6734_ = _e2575_;
                                                        phi_19531_ = _e2357_;
                                                        if !(_e2504_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2578_ = phi_19531_;
                                                    phi_19578_ = _e2578_;
                                                    if _e2578_ {
                                                        break;
                                                    }
                                                    if _e2441_ {
                                                        phi_6878_ = array<f32, 2>(_e2413_, _e2420_);
                                                        phi_6879_ = array<f32, 2>(_e2398_, _e2405_);
                                                    } else {
                                                        let _e2580_ = ((_e2422_ - 1u) & 255u);
                                                        if (_e2580_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e2583_ = scan_scratch[_e2580_];
                                                        let _e2584_ = (256u + _e2580_);
                                                        if (_e2584_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e2587_ = scan_scratch[_e2584_];
                                                        let _e2589_ = (512u + _e2580_);
                                                        if (_e2589_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e2592_ = scan_scratch[_e2589_];
                                                        let _e2593_ = (768u + _e2580_);
                                                        if (_e2593_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        let _e2596_ = scan_scratch[_e2593_];
                                                        phi_6878_ = array<f32, 2>(_e2592_, _e2596_);
                                                        phi_6879_ = array<f32, 2>(_e2583_, _e2587_);
                                                    }
                                                    let _e2599_ = phi_6878_;
                                                    let _e2601_ = phi_6879_;
                                                    if (_e297_ > 0u) {
                                                        if (_e297_ <= 256u) {
                                                            phi_6889_ = (_e297_ - 1u);
                                                        } else {
                                                            phi_6889_ = 255u;
                                                        }
                                                        let _e2606_ = phi_6889_;
                                                        if (_e2606_ < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        if ((256u + _e2606_) < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        if ((512u + _e2606_) < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                        if ((768u + _e2606_) < 1024u) {
                                                        } else {
                                                            phi_19578_ = true;
                                                            break;
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6972_ = vec4<f32>(_e2601_[0], _e849_.y, _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6972_ = vec4<f32>(_e849_.x, _e2601_[0], _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6972_ = vec4<f32>(_e849_.x, _e849_.y, _e2601_[0], _e849_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6972_ = vec4<f32>(_e849_.x, _e849_.y, _e849_.z, _e2601_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2637_ = phi_6972_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6984_ = vec4<f32>(_e2601_[1], _e847_.y, _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6984_ = vec4<f32>(_e847_.x, _e2601_[1], _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6984_ = vec4<f32>(_e847_.x, _e847_.y, _e2601_[1], _e847_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6984_ = vec4<f32>(_e847_.x, _e847_.y, _e847_.z, _e2601_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2661_ = phi_6984_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6996_ = vec4<f32>(_e2599_[0], _e845_.y, _e845_.z, _e845_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6996_ = vec4<f32>(_e845_.x, _e2599_[0], _e845_.z, _e845_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6996_ = vec4<f32>(_e845_.x, _e845_.y, _e2599_[0], _e845_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6996_ = vec4<f32>(_e845_.x, _e845_.y, _e845_.z, _e2599_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2685_ = phi_6996_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_7008_ = vec4<f32>(_e2599_[1], _e843_.y, _e843_.z, _e843_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_7008_ = vec4<f32>(_e843_.x, _e2599_[1], _e843_.z, _e843_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_7008_ = vec4<f32>(_e843_.x, _e843_.y, _e2599_[1], _e843_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_7008_ = vec4<f32>(_e843_.x, _e843_.y, _e843_.z, _e2599_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2709_ = phi_7008_;
                                                    if _e291_ {
                                                        let _e2710_ = (_e1017_ - _e2601_[1]);
                                                        let _e2714_ = bitcast<u32>(((_e2389_ * _e2601_[0]) + (_e2390_ * _e2710_)));
                                                        let _e2715_ = (_e2714_ & 2139095040u);
                                                        if (_e2715_ == 2139095040u) {
                                                            phi_7028_ = true;
                                                        } else {
                                                            phi_7028_ = (_e2715_ == 0u);
                                                        }
                                                        let _e2719_ = phi_7028_;
                                                        let _e2721_ = bitcast<f32>(select(_e2714_, 0u, _e2719_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_7044_ = vec4<f32>(_e2721_, _e839_.y, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_7044_ = vec4<f32>(_e839_.x, _e2721_, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_7044_ = vec4<f32>(_e839_.x, _e839_.y, _e2721_, _e839_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_7044_ = vec4<f32>(_e839_.x, _e839_.y, _e839_.z, _e2721_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2744_ = phi_7044_;
                                                        let _e2749_ = bitcast<u32>(((_e2601_[1] + (_e2390_ * _e2601_[0])) + (_e2391_ * _e2710_)));
                                                        let _e2750_ = (_e2749_ & 2139095040u);
                                                        if (_e2750_ == 2139095040u) {
                                                            phi_7061_ = true;
                                                        } else {
                                                            phi_7061_ = (_e2750_ == 0u);
                                                        }
                                                        let _e2754_ = phi_7061_;
                                                        let _e2756_ = bitcast<f32>(select(_e2749_, 0u, _e2754_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_7077_ = vec4<f32>(_e2756_, _e841_.y, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_7077_ = vec4<f32>(_e841_.x, _e2756_, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_7077_ = vec4<f32>(_e841_.x, _e841_.y, _e2756_, _e841_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_7077_ = vec4<f32>(_e841_.x, _e841_.y, _e841_.z, _e2756_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2779_ = phi_7077_;
                                                        let _e2780_ = (_e1030_ - _e2599_[1]);
                                                        let _e2784_ = bitcast<u32>(((_e2389_ * _e2599_[0]) + (_e2390_ * _e2780_)));
                                                        let _e2785_ = (_e2784_ & 2139095040u);
                                                        if (_e2785_ == 2139095040u) {
                                                            phi_7094_ = true;
                                                        } else {
                                                            phi_7094_ = (_e2785_ == 0u);
                                                        }
                                                        let _e2789_ = phi_7094_;
                                                        let _e2791_ = bitcast<f32>(select(_e2784_, 0u, _e2789_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_7110_ = vec4<f32>(_e2791_, _e835_.y, _e835_.z, _e835_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_7110_ = vec4<f32>(_e835_.x, _e2791_, _e835_.z, _e835_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_7110_ = vec4<f32>(_e835_.x, _e835_.y, _e2791_, _e835_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_7110_ = vec4<f32>(_e835_.x, _e835_.y, _e835_.z, _e2791_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2814_ = phi_7110_;
                                                        let _e2819_ = bitcast<u32>(((_e2599_[1] + (_e2390_ * _e2599_[0])) + (_e2391_ * _e2780_)));
                                                        let _e2820_ = (_e2819_ & 2139095040u);
                                                        if (_e2820_ == 2139095040u) {
                                                            phi_7127_ = true;
                                                        } else {
                                                            phi_7127_ = (_e2820_ == 0u);
                                                        }
                                                        let _e2824_ = phi_7127_;
                                                        let _e2826_ = bitcast<f32>(select(_e2819_, 0u, _e2824_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_7143_ = vec4<f32>(_e2826_, _e837_.y, _e837_.z, _e837_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_7143_ = vec4<f32>(_e837_.x, _e2826_, _e837_.z, _e837_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_7143_ = vec4<f32>(_e837_.x, _e837_.y, _e2826_, _e837_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_7143_ = vec4<f32>(_e837_.x, _e837_.y, _e837_.z, _e2826_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2849_ = phi_7143_;
                                                        phi_7144_ = _e2814_;
                                                        phi_7145_ = _e2849_;
                                                        phi_7146_ = _e2744_;
                                                        phi_7147_ = _e2779_;
                                                    } else {
                                                        phi_7144_ = _e835_;
                                                        phi_7145_ = _e837_;
                                                        phi_7146_ = _e839_;
                                                        phi_7147_ = _e841_;
                                                    }
                                                    let _e2851_ = phi_7144_;
                                                    let _e2853_ = phi_7145_;
                                                    let _e2855_ = phi_7146_;
                                                    let _e2857_ = phi_7147_;
                                                    phi_19581_ = _e2578_;
                                                    phi_7148_ = _e2851_;
                                                    phi_7149_ = _e2853_;
                                                    phi_7150_ = _e2855_;
                                                    phi_7151_ = _e2857_;
                                                    phi_7152_ = _e2709_;
                                                    phi_7153_ = _e2685_;
                                                    phi_7154_ = _e2661_;
                                                    phi_7155_ = _e2637_;
                                                }
                                                let _e3117_ = phi_19581_;
                                                let _e3119_ = phi_7148_;
                                                let _e3121_ = phi_7149_;
                                                let _e3123_ = phi_7150_;
                                                let _e3125_ = phi_7151_;
                                                let _e3127_ = phi_7152_;
                                                let _e3129_ = phi_7153_;
                                                let _e3131_ = phi_7154_;
                                                let _e3133_ = phi_7155_;
                                                phi_19580_ = _e3117_;
                                                phi_7156_ = _e3119_;
                                                phi_7157_ = _e3121_;
                                                phi_7158_ = _e3123_;
                                                phi_7159_ = _e3125_;
                                                phi_7160_ = _e3127_;
                                                phi_7161_ = _e3129_;
                                                phi_7162_ = _e3131_;
                                                phi_7163_ = _e3133_;
                                            } else {
                                                phi_19580_ = _e2357_;
                                                phi_7156_ = _e2359_;
                                                phi_7157_ = _e2361_;
                                                phi_7158_ = _e2363_;
                                                phi_7159_ = _e2365_;
                                                phi_7160_ = _e2367_;
                                                phi_7161_ = _e2369_;
                                                phi_7162_ = _e2371_;
                                                phi_7163_ = _e2373_;
                                            }
                                            let _e3135_ = phi_19580_;
                                            let _e3137_ = phi_7156_;
                                            let _e3139_ = phi_7157_;
                                            let _e3141_ = phi_7158_;
                                            let _e3143_ = phi_7159_;
                                            let _e3145_ = phi_7160_;
                                            let _e3147_ = phi_7161_;
                                            let _e3149_ = phi_7162_;
                                            let _e3151_ = phi_7163_;
                                            phi_19579_ = _e3135_;
                                            phi_2739_ = _e3137_;
                                            phi_2742_ = _e3139_;
                                            phi_2744_ = _e3141_;
                                            phi_2746_ = _e3143_;
                                            phi_2748_ = _e3145_;
                                            phi_2750_ = _e3147_;
                                            phi_2752_ = _e3149_;
                                            phi_2754_ = _e3151_;
                                            phi_2756_ = (_e851_ + 1u);
                                        } else {
                                            phi_19579_ = _e833_;
                                            phi_2739_ = vec4<f32>();
                                            phi_2742_ = vec4<f32>();
                                            phi_2744_ = vec4<f32>();
                                            phi_2746_ = vec4<f32>();
                                            phi_2748_ = vec4<f32>();
                                            phi_2750_ = vec4<f32>();
                                            phi_2752_ = vec4<f32>();
                                            phi_2754_ = vec4<f32>();
                                            phi_2756_ = u32();
                                        }
                                        let _e3154_ = phi_19579_;
                                        let _e3156_ = phi_2739_;
                                        let _e3158_ = phi_2742_;
                                        let _e3160_ = phi_2744_;
                                        let _e3162_ = phi_2746_;
                                        let _e3164_ = phi_2748_;
                                        let _e3166_ = phi_2750_;
                                        let _e3168_ = phi_2752_;
                                        let _e3170_ = phi_2754_;
                                        let _e3172_ = phi_2756_;
                                        phi_19199_ = _e3154_;
                                        phi_2738_ = _e3156_;
                                        phi_2741_ = _e3158_;
                                        phi_2743_ = _e3160_;
                                        phi_2745_ = _e3162_;
                                        phi_2747_ = _e3164_;
                                        phi_2749_ = _e3166_;
                                        phi_2751_ = _e3168_;
                                        phi_2753_ = _e3170_;
                                        phi_2755_ = _e3172_;
                                        phi_19578_ = _e3154_;
                                        if !(_e852_) {
                                            break;
                                        }
                                    }
                                    let _e3175_ = phi_19578_;
                                    if _e3175_ {
                                        break;
                                    }
                                    if _e291_ {
                                        if (_e285_ == 2u) {
                                            let _e4055_ = (_e299_ * select(6u, 3u, _e134_));
                                            let _e4056_ = (_e4055_ < _e100_);
                                            if _e4056_ {
                                                if _e4056_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4059_ = upstream_adjs.member[_e4055_];
                                                phi_7185_ = _e4059_;
                                            } else {
                                                phi_7185_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4061_ = phi_7185_;
                                            let _e4062_ = (_e4055_ + 1u);
                                            let _e4063_ = (_e4062_ < _e100_);
                                            if _e4063_ {
                                                if _e4063_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4066_ = upstream_adjs.member[_e4062_];
                                                phi_7198_ = _e4066_;
                                            } else {
                                                phi_7198_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4068_ = phi_7198_;
                                            let _e4069_ = (_e4055_ + 2u);
                                            let _e4070_ = (_e4069_ < _e100_);
                                            if _e4070_ {
                                                if _e4070_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4073_ = upstream_adjs.member[_e4069_];
                                                phi_7211_ = _e4073_;
                                            } else {
                                                phi_7211_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4075_ = phi_7211_;
                                            if _e134_ {
                                                phi_7254_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_7255_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_7256_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e4076_ = (_e4055_ + 3u);
                                                let _e4077_ = (_e4076_ < _e100_);
                                                if _e4077_ {
                                                    if _e4077_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4080_ = upstream_adjs.member[_e4076_];
                                                    phi_7227_ = _e4080_;
                                                } else {
                                                    phi_7227_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4082_ = phi_7227_;
                                                let _e4083_ = (_e4055_ + 4u);
                                                let _e4084_ = (_e4083_ < _e100_);
                                                if _e4084_ {
                                                    if _e4084_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4087_ = upstream_adjs.member[_e4083_];
                                                    phi_7240_ = _e4087_;
                                                } else {
                                                    phi_7240_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4089_ = phi_7240_;
                                                let _e4090_ = (_e4055_ + 5u);
                                                let _e4091_ = (_e4090_ < _e100_);
                                                if _e4091_ {
                                                    if _e4091_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4094_ = upstream_adjs.member[_e4090_];
                                                    phi_7253_ = _e4094_;
                                                } else {
                                                    phi_7253_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4096_ = phi_7253_;
                                                phi_7254_ = _e4089_;
                                                phi_7255_ = _e4082_;
                                                phi_7256_ = _e4096_;
                                            }
                                            let _e4098_ = phi_7254_;
                                            let _e4100_ = phi_7255_;
                                            let _e4102_ = phi_7256_;
                                            phi_8642_ = _e4098_;
                                            phi_8643_ = _e4100_;
                                            phi_8644_ = _e4068_;
                                            phi_8645_ = _e4061_;
                                            phi_8646_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8647_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8648_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8649_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8650_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8651_ = 0f;
                                            phi_8652_ = array<vec4<f32>, 4>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                            phi_8653_ = _e4102_;
                                            phi_8654_ = _e4075_;
                                        } else {
                                            let _e3177_ = (_e299_ * _e286_);
                                            let _e3178_ = (_e3177_ < _e100_);
                                            if _e3178_ {
                                                if _e3178_ {
                                                } else {
                                                    break;
                                                }
                                                let _e3181_ = upstream_adjs.member[_e3177_];
                                                phi_7269_ = _e3181_;
                                            } else {
                                                phi_7269_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e3183_ = phi_7269_;
                                            if _e134_ {
                                                phi_7286_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e3184_ = (_e3177_ + 1u);
                                                let _e3185_ = (_e3184_ < _e100_);
                                                if _e3185_ {
                                                    if _e3185_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e3188_ = upstream_adjs.member[_e3184_];
                                                    phi_7285_ = _e3188_;
                                                } else {
                                                    phi_7285_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e3190_ = phi_7285_;
                                                phi_7286_ = _e3190_;
                                            }
                                            let _e3192_ = phi_7286_;
                                            let _e3207_ = local_2_;
                                            let _e3212_ = local_3_;
                                            let _e3217_ = local_4_;
                                            let _e3222_ = local_5_;
                                            let _e3231_ = local_6_;
                                            let _e3236_ = local_7_;
                                            let _e3241_ = local_8_;
                                            let _e3246_ = local_9_;
                                            let _e3253_ = bitcast<u32>((((_e200_.x * _e723_.x) + (_e186_.x * _e3207_.x)) + (_e193_.x * _e3231_.x)));
                                            let _e3254_ = (_e3253_ & 2139095040u);
                                            if (_e3254_ == 2139095040u) {
                                                phi_7341_ = true;
                                            } else {
                                                phi_7341_ = (_e3254_ == 0u);
                                            }
                                            let _e3258_ = phi_7341_;
                                            let _e3261_ = bitcast<u32>((((_e200_.y * _e723_.y) + (_e186_.y * _e3212_.y)) + (_e193_.y * _e3236_.y)));
                                            let _e3262_ = (_e3261_ & 2139095040u);
                                            if (_e3262_ == 2139095040u) {
                                                phi_7357_ = true;
                                            } else {
                                                phi_7357_ = (_e3262_ == 0u);
                                            }
                                            let _e3266_ = phi_7357_;
                                            let _e3269_ = bitcast<u32>((((_e200_.z * _e723_.z) + (_e186_.z * _e3217_.z)) + (_e193_.z * _e3241_.z)));
                                            let _e3270_ = (_e3269_ & 2139095040u);
                                            if (_e3270_ == 2139095040u) {
                                                phi_7373_ = true;
                                            } else {
                                                phi_7373_ = (_e3270_ == 0u);
                                            }
                                            let _e3274_ = phi_7373_;
                                            let _e3277_ = bitcast<u32>((((_e200_.w * _e723_.w) + (_e186_.w * _e3222_.w)) + (_e193_.w * _e3246_.w)));
                                            let _e3278_ = (_e3277_ & 2139095040u);
                                            if (_e3278_ == 2139095040u) {
                                                phi_7389_ = true;
                                            } else {
                                                phi_7389_ = (_e3278_ == 0u);
                                            }
                                            let _e3282_ = phi_7389_;
                                            if _e134_ {
                                                phi_7507_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e3294_ = local_10_;
                                                let _e3298_ = local_11_;
                                                let _e3302_ = local_12_;
                                                let _e3306_ = local_13_;
                                                let _e3314_ = local_14_;
                                                let _e3318_ = local_15_;
                                                let _e3322_ = local_16_;
                                                let _e3326_ = local_17_;
                                                let _e3333_ = bitcast<u32>((((_e200_.x * _e721_.x) + (_e186_.x * _e3294_.x)) + (_e193_.x * _e3314_.x)));
                                                let _e3334_ = (_e3333_ & 2139095040u);
                                                if (_e3334_ == 2139095040u) {
                                                    phi_7452_ = true;
                                                } else {
                                                    phi_7452_ = (_e3334_ == 0u);
                                                }
                                                let _e3338_ = phi_7452_;
                                                let _e3341_ = bitcast<u32>((((_e200_.y * _e721_.y) + (_e186_.y * _e3298_.y)) + (_e193_.y * _e3318_.y)));
                                                let _e3342_ = (_e3341_ & 2139095040u);
                                                if (_e3342_ == 2139095040u) {
                                                    phi_7468_ = true;
                                                } else {
                                                    phi_7468_ = (_e3342_ == 0u);
                                                }
                                                let _e3346_ = phi_7468_;
                                                let _e3349_ = bitcast<u32>((((_e200_.z * _e721_.z) + (_e186_.z * _e3302_.z)) + (_e193_.z * _e3322_.z)));
                                                let _e3350_ = (_e3349_ & 2139095040u);
                                                if (_e3350_ == 2139095040u) {
                                                    phi_7484_ = true;
                                                } else {
                                                    phi_7484_ = (_e3350_ == 0u);
                                                }
                                                let _e3354_ = phi_7484_;
                                                let _e3357_ = bitcast<u32>((((_e200_.w * _e721_.w) + (_e186_.w * _e3306_.w)) + (_e193_.w * _e3326_.w)));
                                                let _e3358_ = (_e3357_ & 2139095040u);
                                                if (_e3358_ == 2139095040u) {
                                                    phi_7500_ = true;
                                                } else {
                                                    phi_7500_ = (_e3358_ == 0u);
                                                }
                                                let _e3362_ = phi_7500_;
                                                phi_7507_ = vec4<f32>(bitcast<f32>(select(_e3333_, 0u, _e3338_)), bitcast<f32>(select(_e3341_, 0u, _e3346_)), bitcast<f32>(select(_e3349_, 0u, _e3354_)), bitcast<f32>(select(_e3357_, 0u, _e3362_)));
                                            }
                                            let _e3367_ = phi_7507_;
                                            let _e3368_ = bitcast<u32>(bitcast<f32>(select(_e3253_, 0u, _e3258_)));
                                            let _e3369_ = (_e3368_ & 2139095040u);
                                            if (_e3369_ == 2139095040u) {
                                                phi_7518_ = true;
                                            } else {
                                                phi_7518_ = (_e3369_ == 0u);
                                            }
                                            let _e3373_ = phi_7518_;
                                            let _e3375_ = bitcast<f32>(select(_e3368_, 0u, _e3373_));
                                            let _e3376_ = bitcast<u32>(bitcast<f32>(select(_e3261_, 0u, _e3266_)));
                                            let _e3377_ = (_e3376_ & 2139095040u);
                                            if (_e3377_ == 2139095040u) {
                                                phi_7534_ = true;
                                            } else {
                                                phi_7534_ = (_e3377_ == 0u);
                                            }
                                            let _e3381_ = phi_7534_;
                                            let _e3383_ = bitcast<f32>(select(_e3376_, 0u, _e3381_));
                                            let _e3384_ = bitcast<u32>(bitcast<f32>(select(_e3269_, 0u, _e3274_)));
                                            let _e3385_ = (_e3384_ & 2139095040u);
                                            if (_e3385_ == 2139095040u) {
                                                phi_7550_ = true;
                                            } else {
                                                phi_7550_ = (_e3385_ == 0u);
                                            }
                                            let _e3389_ = phi_7550_;
                                            let _e3391_ = bitcast<f32>(select(_e3384_, 0u, _e3389_));
                                            let _e3392_ = bitcast<u32>(bitcast<f32>(select(_e3277_, 0u, _e3282_)));
                                            let _e3393_ = (_e3392_ & 2139095040u);
                                            if (_e3393_ == 2139095040u) {
                                                phi_7566_ = true;
                                            } else {
                                                phi_7566_ = (_e3393_ == 0u);
                                            }
                                            let _e3397_ = phi_7566_;
                                            let _e3399_ = bitcast<f32>(select(_e3392_, 0u, _e3397_));
                                            if _e134_ {
                                                phi_8414_ = type_30_(array<vec4<f32>, 4>((_e3183_ * _e3375_), (_e3183_ * _e3383_), (_e3183_ * _e3391_), (_e3183_ * _e3399_)), vec4<f32>(((((_e3183_.x * _e207_.x) + (_e3183_.y * _e207_.y)) + (_e3183_.z * _e207_.z)) + (_e3183_.w * _e207_.w)), ((((_e3183_.x * _e214_.x) + (_e3183_.y * _e214_.y)) + (_e3183_.z * _e214_.z)) + (_e3183_.w * _e214_.w)), ((((_e3183_.x * _e221_.x) + (_e3183_.y * _e221_.y)) + (_e3183_.z * _e221_.z)) + (_e3183_.w * _e221_.w)), ((((_e3183_.x * _e228_.x) + (_e3183_.y * _e228_.y)) + (_e3183_.z * _e228_.z)) + (_e3183_.w * _e228_.w))), vec4<f32>(0f, 0f, 0f, 0f), 0f);
                                            } else {
                                                let _e3401_ = bitcast<u32>(_e3367_.x);
                                                let _e3402_ = (_e3401_ & 2139095040u);
                                                if (_e3402_ == 2139095040u) {
                                                    phi_7653_ = true;
                                                } else {
                                                    phi_7653_ = (_e3402_ == 0u);
                                                }
                                                let _e3406_ = phi_7653_;
                                                let _e3408_ = bitcast<f32>(select(_e3401_, 0u, _e3406_));
                                                let _e3410_ = bitcast<u32>(_e3367_.y);
                                                let _e3411_ = (_e3410_ & 2139095040u);
                                                if (_e3411_ == 2139095040u) {
                                                    phi_7670_ = true;
                                                } else {
                                                    phi_7670_ = (_e3411_ == 0u);
                                                }
                                                let _e3415_ = phi_7670_;
                                                let _e3417_ = bitcast<f32>(select(_e3410_, 0u, _e3415_));
                                                let _e3419_ = bitcast<u32>(_e3367_.z);
                                                let _e3420_ = (_e3419_ & 2139095040u);
                                                if (_e3420_ == 2139095040u) {
                                                    phi_7687_ = true;
                                                } else {
                                                    phi_7687_ = (_e3420_ == 0u);
                                                }
                                                let _e3424_ = phi_7687_;
                                                let _e3426_ = bitcast<f32>(select(_e3419_, 0u, _e3424_));
                                                let _e3428_ = bitcast<u32>(_e3367_.w);
                                                let _e3429_ = (_e3428_ & 2139095040u);
                                                if (_e3429_ == 2139095040u) {
                                                    phi_7704_ = true;
                                                } else {
                                                    phi_7704_ = (_e3429_ == 0u);
                                                }
                                                let _e3433_ = phi_7704_;
                                                let _e3435_ = bitcast<f32>(select(_e3428_, 0u, _e3433_));
                                                let _e3436_ = bitcast<u32>(_e3375_);
                                                let _e3437_ = (_e3436_ & 2139095040u);
                                                if (_e3437_ == 2139095040u) {
                                                    phi_7720_ = true;
                                                } else {
                                                    phi_7720_ = (_e3437_ == 0u);
                                                }
                                                let _e3441_ = phi_7720_;
                                                let _e3443_ = bitcast<f32>(select(_e3436_, 0u, _e3441_));
                                                let _e3444_ = bitcast<u32>(_e3383_);
                                                let _e3445_ = (_e3444_ & 2139095040u);
                                                if (_e3445_ == 2139095040u) {
                                                    phi_7736_ = true;
                                                } else {
                                                    phi_7736_ = (_e3445_ == 0u);
                                                }
                                                let _e3449_ = phi_7736_;
                                                let _e3451_ = bitcast<f32>(select(_e3444_, 0u, _e3449_));
                                                let _e3452_ = bitcast<u32>(_e3391_);
                                                let _e3453_ = (_e3452_ & 2139095040u);
                                                if (_e3453_ == 2139095040u) {
                                                    phi_7752_ = true;
                                                } else {
                                                    phi_7752_ = (_e3453_ == 0u);
                                                }
                                                let _e3457_ = phi_7752_;
                                                let _e3459_ = bitcast<f32>(select(_e3452_, 0u, _e3457_));
                                                let _e3460_ = bitcast<u32>(_e3399_);
                                                let _e3461_ = (_e3460_ & 2139095040u);
                                                if (_e3461_ == 2139095040u) {
                                                    phi_7768_ = true;
                                                } else {
                                                    phi_7768_ = (_e3461_ == 0u);
                                                }
                                                let _e3465_ = phi_7768_;
                                                let _e3467_ = bitcast<f32>(select(_e3460_, 0u, _e3465_));
                                                let _e3512_ = bitcast<u32>((((_e207_.x * _e3443_) + (_e214_.x * _e3451_)) + ((_e221_.x * _e3459_) + (_e228_.x * _e3467_))));
                                                let _e3513_ = (_e3512_ & 2139095040u);
                                                if (_e3513_ == 2139095040u) {
                                                    phi_7828_ = true;
                                                } else {
                                                    phi_7828_ = (_e3513_ == 0u);
                                                }
                                                let _e3517_ = phi_7828_;
                                                let _e3519_ = bitcast<f32>(select(_e3512_, 0u, _e3517_));
                                                let _e3520_ = bitcast<u32>((((_e207_.y * _e3443_) + (_e214_.y * _e3451_)) + ((_e221_.y * _e3459_) + (_e228_.y * _e3467_))));
                                                let _e3521_ = (_e3520_ & 2139095040u);
                                                if (_e3521_ == 2139095040u) {
                                                    phi_7844_ = true;
                                                } else {
                                                    phi_7844_ = (_e3521_ == 0u);
                                                }
                                                let _e3525_ = phi_7844_;
                                                let _e3527_ = bitcast<f32>(select(_e3520_, 0u, _e3525_));
                                                let _e3528_ = bitcast<u32>((((_e207_.z * _e3443_) + (_e214_.z * _e3451_)) + ((_e221_.z * _e3459_) + (_e228_.z * _e3467_))));
                                                let _e3529_ = (_e3528_ & 2139095040u);
                                                if (_e3529_ == 2139095040u) {
                                                    phi_7860_ = true;
                                                } else {
                                                    phi_7860_ = (_e3529_ == 0u);
                                                }
                                                let _e3533_ = phi_7860_;
                                                let _e3535_ = bitcast<f32>(select(_e3528_, 0u, _e3533_));
                                                let _e3536_ = bitcast<u32>((((_e207_.w * _e3443_) + (_e214_.w * _e3451_)) + ((_e221_.w * _e3459_) + (_e228_.w * _e3467_))));
                                                let _e3537_ = (_e3536_ & 2139095040u);
                                                if (_e3537_ == 2139095040u) {
                                                    phi_7876_ = true;
                                                } else {
                                                    phi_7876_ = (_e3537_ == 0u);
                                                }
                                                let _e3541_ = phi_7876_;
                                                let _e3543_ = bitcast<f32>(select(_e3536_, 0u, _e3541_));
                                                let _e3544_ = bitcast<u32>(_e3408_);
                                                let _e3545_ = (_e3544_ & 2139095040u);
                                                if (_e3545_ == 2139095040u) {
                                                    phi_7892_ = true;
                                                } else {
                                                    phi_7892_ = (_e3545_ == 0u);
                                                }
                                                let _e3549_ = phi_7892_;
                                                let _e3551_ = bitcast<f32>(select(_e3544_, 0u, _e3549_));
                                                let _e3552_ = bitcast<u32>(_e3417_);
                                                let _e3553_ = (_e3552_ & 2139095040u);
                                                if (_e3553_ == 2139095040u) {
                                                    phi_7908_ = true;
                                                } else {
                                                    phi_7908_ = (_e3553_ == 0u);
                                                }
                                                let _e3557_ = phi_7908_;
                                                let _e3559_ = bitcast<f32>(select(_e3552_, 0u, _e3557_));
                                                let _e3560_ = bitcast<u32>(_e3426_);
                                                let _e3561_ = (_e3560_ & 2139095040u);
                                                if (_e3561_ == 2139095040u) {
                                                    phi_7924_ = true;
                                                } else {
                                                    phi_7924_ = (_e3561_ == 0u);
                                                }
                                                let _e3565_ = phi_7924_;
                                                let _e3567_ = bitcast<f32>(select(_e3560_, 0u, _e3565_));
                                                let _e3568_ = bitcast<u32>(_e3435_);
                                                let _e3569_ = (_e3568_ & 2139095040u);
                                                if (_e3569_ == 2139095040u) {
                                                    phi_7940_ = true;
                                                } else {
                                                    phi_7940_ = (_e3569_ == 0u);
                                                }
                                                let _e3573_ = phi_7940_;
                                                let _e3575_ = bitcast<f32>(select(_e3568_, 0u, _e3573_));
                                                let _e3604_ = bitcast<u32>((((_e207_.x * _e3551_) + (_e214_.x * _e3559_)) + ((_e221_.x * _e3567_) + (_e228_.x * _e3575_))));
                                                let _e3605_ = (_e3604_ & 2139095040u);
                                                if (_e3605_ == 2139095040u) {
                                                    phi_8000_ = true;
                                                } else {
                                                    phi_8000_ = (_e3605_ == 0u);
                                                }
                                                let _e3609_ = phi_8000_;
                                                let _e3611_ = bitcast<f32>(select(_e3604_, 0u, _e3609_));
                                                let _e3612_ = bitcast<u32>((((_e207_.y * _e3551_) + (_e214_.y * _e3559_)) + ((_e221_.y * _e3567_) + (_e228_.y * _e3575_))));
                                                let _e3613_ = (_e3612_ & 2139095040u);
                                                if (_e3613_ == 2139095040u) {
                                                    phi_8016_ = true;
                                                } else {
                                                    phi_8016_ = (_e3613_ == 0u);
                                                }
                                                let _e3617_ = phi_8016_;
                                                let _e3619_ = bitcast<f32>(select(_e3612_, 0u, _e3617_));
                                                let _e3620_ = bitcast<u32>((((_e207_.z * _e3551_) + (_e214_.z * _e3559_)) + ((_e221_.z * _e3567_) + (_e228_.z * _e3575_))));
                                                let _e3621_ = (_e3620_ & 2139095040u);
                                                if (_e3621_ == 2139095040u) {
                                                    phi_8032_ = true;
                                                } else {
                                                    phi_8032_ = (_e3621_ == 0u);
                                                }
                                                let _e3625_ = phi_8032_;
                                                let _e3627_ = bitcast<f32>(select(_e3620_, 0u, _e3625_));
                                                let _e3628_ = bitcast<u32>((((_e207_.w * _e3551_) + (_e214_.w * _e3559_)) + ((_e221_.w * _e3567_) + (_e228_.w * _e3575_))));
                                                let _e3629_ = (_e3628_ & 2139095040u);
                                                if (_e3629_ == 2139095040u) {
                                                    phi_8048_ = true;
                                                } else {
                                                    phi_8048_ = (_e3629_ == 0u);
                                                }
                                                let _e3633_ = phi_8048_;
                                                let _e3635_ = bitcast<f32>(select(_e3628_, 0u, _e3633_));
                                                if (_e235_.x >= 0f) {
                                                    phi_8059_ = (_e235_.x <= 2f);
                                                } else {
                                                    phi_8059_ = false;
                                                }
                                                let _e3639_ = phi_8059_;
                                                let _e3640_ = bitcast<u32>(_e235_.x);
                                                let _e3641_ = (_e3640_ & 2139095040u);
                                                let _e3642_ = (_e3641_ == 2139095040u);
                                                if _e3642_ {
                                                    if ((_e3640_ & 2147483647u) > 2139095040u) {
                                                        phi_8125_ = 0f;
                                                    } else {
                                                        if ((_e3640_ & 2147483648u) == 0u) {
                                                            phi_8124_ = 2f;
                                                        } else {
                                                            phi_8124_ = 0f;
                                                        }
                                                        let _e3659_ = phi_8124_;
                                                        phi_8125_ = _e3659_;
                                                    }
                                                    let _e3661_ = phi_8125_;
                                                    phi_8184_ = _e3661_;
                                                } else {
                                                    if (_e235_.x < 0f) {
                                                        phi_8183_ = 0f;
                                                    } else {
                                                        if (_e235_.x > 2f) {
                                                            phi_8182_ = 2f;
                                                        } else {
                                                            if _e3642_ {
                                                                phi_8176_ = true;
                                                            } else {
                                                                phi_8176_ = (_e3641_ == 0u);
                                                            }
                                                            let _e3647_ = phi_8176_;
                                                            phi_8182_ = bitcast<f32>(select(_e3640_, 0u, _e3647_));
                                                        }
                                                        let _e3651_ = phi_8182_;
                                                        phi_8183_ = _e3651_;
                                                    }
                                                    let _e3653_ = phi_8183_;
                                                    phi_8184_ = _e3653_;
                                                }
                                                let _e3663_ = phi_8184_;
                                                let _e3668_ = ((_e3519_ + _e3611_) * 0.5f);
                                                let _e3669_ = ((_e3527_ + _e3619_) * 0.5f);
                                                let _e3670_ = ((_e3535_ + _e3627_) * 0.5f);
                                                let _e3671_ = ((_e3543_ + _e3635_) * 0.5f);
                                                if _e3639_ {
                                                    phi_8227_ = (((((_e3183_.x * (_e3668_ - _e3519_)) + (_e3183_.y * (_e3669_ - _e3527_))) + (_e3183_.z * (_e3670_ - _e3535_))) + (_e3183_.w * (_e3671_ - _e3543_))) + ((((_e3192_.x * (_e3668_ - _e3611_)) + (_e3192_.y * (_e3669_ - _e3619_))) + (_e3192_.z * (_e3670_ - _e3627_))) + (_e3192_.w * (_e3671_ - _e3635_))));
                                                } else {
                                                    phi_8227_ = 0f;
                                                }
                                                let _e3704_ = phi_8227_;
                                                let _e3705_ = (0.5f * _e3663_);
                                                let _e3706_ = (1f - _e3705_);
                                                let _e3723_ = ((_e3183_.x * _e3706_) + (_e3192_.x * _e3705_));
                                                let _e3724_ = ((_e3183_.y * _e3706_) + (_e3192_.y * _e3705_));
                                                let _e3725_ = ((_e3183_.z * _e3706_) + (_e3192_.z * _e3705_));
                                                let _e3726_ = ((_e3183_.w * _e3706_) + (_e3192_.w * _e3705_));
                                                let _e3735_ = ((_e3192_.x * _e3706_) + (_e3183_.x * _e3705_));
                                                let _e3736_ = ((_e3192_.y * _e3706_) + (_e3183_.y * _e3705_));
                                                let _e3737_ = ((_e3192_.z * _e3706_) + (_e3183_.z * _e3705_));
                                                let _e3738_ = ((_e3192_.w * _e3706_) + (_e3183_.w * _e3705_));
                                                phi_8414_ = type_30_(array<vec4<f32>, 4>(vec4<f32>(((_e3723_ * _e3375_) + (_e3735_ * _e3408_)), ((_e3724_ * _e3375_) + (_e3736_ * _e3408_)), ((_e3725_ * _e3375_) + (_e3737_ * _e3408_)), ((_e3726_ * _e3375_) + (_e3738_ * _e3408_))), vec4<f32>(((_e3723_ * _e3383_) + (_e3735_ * _e3417_)), ((_e3724_ * _e3383_) + (_e3736_ * _e3417_)), ((_e3725_ * _e3383_) + (_e3737_ * _e3417_)), ((_e3726_ * _e3383_) + (_e3738_ * _e3417_))), vec4<f32>(((_e3723_ * _e3391_) + (_e3735_ * _e3426_)), ((_e3724_ * _e3391_) + (_e3736_ * _e3426_)), ((_e3725_ * _e3391_) + (_e3737_ * _e3426_)), ((_e3726_ * _e3391_) + (_e3738_ * _e3426_))), vec4<f32>(((_e3723_ * _e3399_) + (_e3735_ * _e3435_)), ((_e3724_ * _e3399_) + (_e3736_ * _e3435_)), ((_e3725_ * _e3399_) + (_e3737_ * _e3435_)), ((_e3726_ * _e3399_) + (_e3738_ * _e3435_)))), vec4<f32>(((((_e3723_ * _e207_.x) + (_e3724_ * _e207_.y)) + (_e3725_ * _e207_.z)) + (_e3726_ * _e207_.w)), ((((_e3723_ * _e214_.x) + (_e3724_ * _e214_.y)) + (_e3725_ * _e214_.z)) + (_e3726_ * _e214_.w)), ((((_e3723_ * _e221_.x) + (_e3724_ * _e221_.y)) + (_e3725_ * _e221_.z)) + (_e3726_ * _e221_.w)), ((((_e3723_ * _e228_.x) + (_e3724_ * _e228_.y)) + (_e3725_ * _e228_.z)) + (_e3726_ * _e228_.w))), vec4<f32>(((((_e3735_ * _e207_.x) + (_e3736_ * _e207_.y)) + (_e3737_ * _e207_.z)) + (_e3738_ * _e207_.w)), ((((_e3735_ * _e214_.x) + (_e3736_ * _e214_.y)) + (_e3737_ * _e214_.z)) + (_e3738_ * _e214_.w)), ((((_e3735_ * _e221_.x) + (_e3736_ * _e221_.y)) + (_e3737_ * _e221_.z)) + (_e3738_ * _e221_.w)), ((((_e3735_ * _e228_.x) + (_e3736_ * _e228_.y)) + (_e3737_ * _e228_.z)) + (_e3738_ * _e228_.w))), _e3704_);
                                            }
                                            let _e3907_ = phi_8414_;
                                            let _e3922_ = local_18_;
                                            let _e3927_ = local_19_;
                                            let _e3932_ = local_20_;
                                            let _e3937_ = local_21_;
                                            let _e3950_ = local_22_;
                                            let _e3954_ = local_23_;
                                            let _e3958_ = local_24_;
                                            let _e3962_ = local_25_;
                                            if _e134_ {
                                                phi_8539_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_8540_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_8541_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                phi_8539_ = (_e3907_.member_2_ * _e193_);
                                                phi_8540_ = (_e3907_.member_2_ * _e186_);
                                                phi_8541_ = (_e3907_.member_2_ * _e200_);
                                            }
                                            let _e4002_ = phi_8539_;
                                            let _e4004_ = phi_8540_;
                                            let _e4006_ = phi_8541_;
                                            if ((_e132_ & 2u) != 0u) {
                                                let _e4009_ = ((_e300_ * _e286_) + (_e299_ * _e287_));
                                                let _e4010_ = (_e4009_ < _e100_);
                                                if _e4010_ {
                                                    if _e4010_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4013_ = upstream_adjs.member[_e4009_];
                                                    phi_8559_ = _e4013_;
                                                } else {
                                                    phi_8559_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4015_ = phi_8559_;
                                                let _e4018_ = (_e4009_ + 1u);
                                                let _e4019_ = (_e4018_ < _e100_);
                                                if _e4019_ {
                                                    if _e4019_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4022_ = upstream_adjs.member[_e4018_];
                                                    phi_8574_ = _e4022_;
                                                } else {
                                                    phi_8574_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4024_ = phi_8574_;
                                                if _e134_ {
                                                    phi_8636_ = _e4002_;
                                                    phi_8637_ = _e4004_;
                                                } else {
                                                    let _e4027_ = (_e4009_ + 2u);
                                                    let _e4028_ = (_e4027_ < _e100_);
                                                    if _e4028_ {
                                                        if _e4028_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e4031_ = upstream_adjs.member[_e4027_];
                                                        phi_8592_ = _e4031_;
                                                    } else {
                                                        phi_8592_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e4033_ = phi_8592_;
                                                    let _e4035_ = (_e4009_ + 3u);
                                                    let _e4036_ = (_e4035_ < _e100_);
                                                    if _e4036_ {
                                                        if _e4036_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e4039_ = upstream_adjs.member[_e4035_];
                                                        phi_8620_ = _e4039_;
                                                    } else {
                                                        phi_8620_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e4041_ = phi_8620_;
                                                    phi_8636_ = (_e4002_ + _e4041_);
                                                    phi_8637_ = (_e4004_ + _e4033_);
                                                }
                                                let _e4044_ = phi_8636_;
                                                let _e4046_ = phi_8637_;
                                                phi_8638_ = _e4044_;
                                                phi_8639_ = _e4046_;
                                                phi_8640_ = (vec4<f32>((_e3907_.member_1_.x * _e193_.x), (_e3907_.member_1_.y * _e193_.y), (_e3907_.member_1_.z * _e193_.z), (_e3907_.member_1_.w * _e193_.w)) + _e4024_);
                                                phi_8641_ = (vec4<f32>((_e3907_.member_1_.x * _e186_.x), (_e3907_.member_1_.y * _e186_.y), (_e3907_.member_1_.z * _e186_.z), (_e3907_.member_1_.w * _e186_.w)) + _e4015_);
                                            } else {
                                                phi_8638_ = _e4002_;
                                                phi_8639_ = _e4004_;
                                                phi_8640_ = (_e3907_.member_1_ * _e193_);
                                                phi_8641_ = (_e3907_.member_1_ * _e186_);
                                            }
                                            let _e4048_ = phi_8638_;
                                            let _e4050_ = phi_8639_;
                                            let _e4052_ = phi_8640_;
                                            let _e4054_ = phi_8641_;
                                            phi_8642_ = _e4048_;
                                            phi_8643_ = _e4050_;
                                            phi_8644_ = _e4052_;
                                            phi_8645_ = _e4054_;
                                            phi_8646_ = _e4006_;
                                            phi_8647_ = (_e3907_.member_1_ * _e200_);
                                            phi_8648_ = vec4<f32>(((_e3907_.member_1_.x * _e723_.x) + (_e3907_.member_2_.x * _e721_.x)), ((_e3907_.member_1_.y * _e723_.y) + (_e3907_.member_2_.y * _e721_.y)), ((_e3907_.member_1_.z * _e723_.z) + (_e3907_.member_2_.z * _e721_.z)), ((_e3907_.member_1_.w * _e723_.w) + (_e3907_.member_2_.w * _e721_.w)));
                                            phi_8649_ = vec4<f32>(((_e3907_.member_1_.x * _e3231_.x) + (_e3907_.member_2_.x * _e3950_.x)), ((_e3907_.member_1_.y * _e3236_.y) + (_e3907_.member_2_.y * _e3954_.y)), ((_e3907_.member_1_.z * _e3241_.z) + (_e3907_.member_2_.z * _e3958_.z)), ((_e3907_.member_1_.w * _e3246_.w) + (_e3907_.member_2_.w * _e3962_.w)));
                                            phi_8650_ = vec4<f32>(((_e3907_.member_1_.x * _e3207_.x) + (_e3907_.member_2_.x * _e3922_.x)), ((_e3907_.member_1_.y * _e3212_.y) + (_e3907_.member_2_.y * _e3927_.y)), ((_e3907_.member_1_.z * _e3217_.z) + (_e3907_.member_2_.z * _e3932_.z)), ((_e3907_.member_1_.w * _e3222_.w) + (_e3907_.member_2_.w * _e3937_.w)));
                                            phi_8651_ = _e3907_.member_3_;
                                            phi_8652_ = _e3907_.member;
                                            phi_8653_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8654_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e4104_ = phi_8642_;
                                        let _e4106_ = phi_8643_;
                                        let _e4108_ = phi_8644_;
                                        let _e4110_ = phi_8645_;
                                        let _e4112_ = phi_8646_;
                                        let _e4114_ = phi_8647_;
                                        let _e4116_ = phi_8648_;
                                        let _e4118_ = phi_8649_;
                                        let _e4120_ = phi_8650_;
                                        let _e4122_ = phi_8651_;
                                        let _e4124_ = phi_8652_;
                                        let _e4126_ = phi_8653_;
                                        let _e4128_ = phi_8654_;
                                        phi_8655_ = _e4104_;
                                        phi_8656_ = _e4106_;
                                        phi_8657_ = _e4108_;
                                        phi_8658_ = _e4110_;
                                        phi_8659_ = _e4112_;
                                        phi_8660_ = _e4114_;
                                        phi_8661_ = _e4116_;
                                        phi_8662_ = _e4118_;
                                        phi_8663_ = _e4120_;
                                        phi_8664_ = _e4122_;
                                        phi_8665_ = _e4124_;
                                        phi_8666_ = _e4126_;
                                        phi_8667_ = _e4128_;
                                    } else {
                                        phi_8655_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8656_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8657_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8658_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8659_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8660_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8661_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8662_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8663_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8664_ = 0f;
                                        phi_8665_ = array<vec4<f32>, 4>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                        phi_8666_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8667_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e4130_ = phi_8655_;
                                    let _e4132_ = phi_8656_;
                                    let _e4134_ = phi_8657_;
                                    let _e4136_ = phi_8658_;
                                    let _e4138_ = phi_8659_;
                                    let _e4140_ = phi_8660_;
                                    let _e4142_ = phi_8661_;
                                    let _e4144_ = phi_8662_;
                                    let _e4146_ = phi_8663_;
                                    let _e4148_ = phi_8664_;
                                    let _e4150_ = phi_8665_;
                                    let _e4152_ = phi_8666_;
                                    let _e4154_ = phi_8667_;
                                    phi_19681_ = _e3175_;
                                    phi_8669_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8672_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8674_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8676_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8678_ = _e4138_;
                                    phi_8680_ = _e4140_;
                                    phi_8682_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8684_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8686_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8688_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8690_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8692_ = 0u;
                                    loop {
                                        let _e4156_ = phi_19681_;
                                        let _e4158_ = phi_8669_;
                                        let _e4160_ = phi_8672_;
                                        let _e4162_ = phi_8674_;
                                        let _e4164_ = phi_8676_;
                                        let _e4166_ = phi_8678_;
                                        let _e4168_ = phi_8680_;
                                        let _e4170_ = phi_8682_;
                                        let _e4172_ = phi_8684_;
                                        let _e4174_ = phi_8686_;
                                        let _e4176_ = phi_8688_;
                                        let _e4178_ = phi_8690_;
                                        let _e4180_ = phi_8692_;
                                        local_42_ = _e4168_;
                                        local_43_ = _e4168_;
                                        local_44_ = _e4168_;
                                        local_45_ = _e4168_;
                                        local_46_ = _e4166_;
                                        local_47_ = _e4166_;
                                        local_48_ = _e4166_;
                                        local_49_ = _e4166_;
                                        local_50_ = _e4168_;
                                        local_51_ = _e4166_;
                                        local_52_ = _e4168_;
                                        local_53_ = _e4166_;
                                        local_54_ = _e4168_;
                                        local_55_ = _e4166_;
                                        local_56_ = _e4168_;
                                        local_57_ = _e4166_;
                                        local_58_ = _e4168_;
                                        local_59_ = _e4168_;
                                        local_60_ = _e4168_;
                                        local_61_ = _e4168_;
                                        local_62_ = _e4168_;
                                        local_63_ = _e4168_;
                                        local_64_ = _e4168_;
                                        local_65_ = _e4164_;
                                        local_66_ = _e4164_;
                                        local_67_ = _e4164_;
                                        local_68_ = _e4164_;
                                        local_69_ = _e4162_;
                                        local_70_ = _e4162_;
                                        local_71_ = _e4162_;
                                        local_72_ = _e4162_;
                                        local_73_ = _e4160_;
                                        local_74_ = _e4160_;
                                        local_75_ = _e4160_;
                                        local_76_ = _e4160_;
                                        local_77_ = _e4158_;
                                        local_78_ = _e4158_;
                                        local_79_ = _e4158_;
                                        local_80_ = _e4158_;
                                        local_81_ = _e4164_;
                                        local_82_ = _e4164_;
                                        local_83_ = _e4164_;
                                        local_84_ = _e4164_;
                                        local_85_ = _e4160_;
                                        local_86_ = _e4160_;
                                        local_87_ = _e4160_;
                                        local_88_ = _e4160_;
                                        local_89_ = _e4178_;
                                        local_90_ = _e4178_;
                                        local_91_ = _e4178_;
                                        local_92_ = _e4178_;
                                        local_93_ = _e4176_;
                                        local_94_ = _e4176_;
                                        local_95_ = _e4176_;
                                        local_96_ = _e4176_;
                                        local_97_ = _e4174_;
                                        local_98_ = _e4174_;
                                        local_99_ = _e4174_;
                                        local_100_ = _e4174_;
                                        local_101_ = _e4172_;
                                        local_102_ = _e4172_;
                                        local_103_ = _e4172_;
                                        local_104_ = _e4172_;
                                        local_105_ = _e4170_;
                                        local_106_ = _e4170_;
                                        local_107_ = _e4170_;
                                        local_108_ = _e4170_;
                                        let _e4181_ = (_e4180_ < 4u);
                                        if _e4181_ {
                                            let _e4182_ = (_e4180_ & 3u);
                                            switch bitcast<i32>(_e4182_) {
                                                case 0: {
                                                    phi_8710_ = _e151_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8710_ = _e151_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8710_ = _e151_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8710_ = _e151_.w;
                                                    break;
                                                }
                                            }
                                            let _e4189_ = phi_8710_;
                                            let _e4190_ = bitcast<u32>(_e4189_);
                                            let _e4191_ = (_e4190_ & 2139095040u);
                                            let _e4192_ = (_e4191_ == 2139095040u);
                                            if _e4192_ {
                                                if ((_e4190_ & 2147483647u) > 2139095040u) {
                                                    phi_8776_ = 0.00001f;
                                                } else {
                                                    if ((_e4190_ & 2147483648u) == 0u) {
                                                        phi_8775_ = 64f;
                                                    } else {
                                                        phi_8775_ = 0.00001f;
                                                    }
                                                    let _e4209_ = phi_8775_;
                                                    phi_8776_ = _e4209_;
                                                }
                                                let _e4211_ = phi_8776_;
                                                phi_8835_ = _e4211_;
                                            } else {
                                                if (_e4189_ < 0.00001f) {
                                                    phi_8834_ = 0.00001f;
                                                } else {
                                                    if (_e4189_ > 64f) {
                                                        phi_8833_ = 64f;
                                                    } else {
                                                        if _e4192_ {
                                                            phi_8827_ = true;
                                                        } else {
                                                            phi_8827_ = (_e4191_ == 0u);
                                                        }
                                                        let _e4197_ = phi_8827_;
                                                        phi_8833_ = bitcast<f32>(select(_e4190_, 0u, _e4197_));
                                                    }
                                                    let _e4201_ = phi_8833_;
                                                    phi_8834_ = _e4201_;
                                                }
                                                let _e4203_ = phi_8834_;
                                                phi_8835_ = _e4203_;
                                            }
                                            let _e4213_ = phi_8835_;
                                            switch bitcast<i32>(_e4182_) {
                                                case 0: {
                                                    phi_8846_ = _e158_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8846_ = _e158_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8846_ = _e158_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8846_ = _e158_.w;
                                                    break;
                                                }
                                            }
                                            let _e4220_ = phi_8846_;
                                            let _e4221_ = bitcast<u32>(_e4220_);
                                            let _e4222_ = (_e4221_ & 2139095040u);
                                            let _e4223_ = (_e4222_ == 2139095040u);
                                            if _e4223_ {
                                                if ((_e4221_ & 2147483647u) > 2139095040u) {
                                                    phi_8912_ = 0f;
                                                } else {
                                                    if ((_e4221_ & 2147483648u) == 0u) {
                                                        phi_8911_ = 8f;
                                                    } else {
                                                        phi_8911_ = 0f;
                                                    }
                                                    let _e4240_ = phi_8911_;
                                                    phi_8912_ = _e4240_;
                                                }
                                                let _e4242_ = phi_8912_;
                                                phi_8971_ = _e4242_;
                                            } else {
                                                if (_e4220_ < 0f) {
                                                    phi_8970_ = 0f;
                                                } else {
                                                    if (_e4220_ > 8f) {
                                                        phi_8969_ = 8f;
                                                    } else {
                                                        if _e4223_ {
                                                            phi_8963_ = true;
                                                        } else {
                                                            phi_8963_ = (_e4222_ == 0u);
                                                        }
                                                        let _e4228_ = phi_8963_;
                                                        phi_8969_ = bitcast<f32>(select(_e4221_, 0u, _e4228_));
                                                    }
                                                    let _e4232_ = phi_8969_;
                                                    phi_8970_ = _e4232_;
                                                }
                                                let _e4234_ = phi_8970_;
                                                phi_8971_ = _e4234_;
                                            }
                                            let _e4244_ = phi_8971_;
                                            switch bitcast<i32>(_e4182_) {
                                                case 0: {
                                                    phi_8982_ = _e165_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8982_ = _e165_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8982_ = _e165_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8982_ = _e165_.w;
                                                    break;
                                                }
                                            }
                                            let _e4251_ = phi_8982_;
                                            let _e4252_ = bitcast<u32>(_e4251_);
                                            let _e4253_ = (_e4252_ & 2139095040u);
                                            let _e4254_ = (_e4253_ == 2139095040u);
                                            if _e4254_ {
                                                if ((_e4252_ & 2147483647u) > 2139095040u) {
                                                    phi_9049_ = 0f;
                                                } else {
                                                    if ((_e4252_ & 2147483648u) == 0u) {
                                                        phi_9048_ = 5f;
                                                    } else {
                                                        phi_9048_ = -5f;
                                                    }
                                                    let _e4271_ = phi_9048_;
                                                    phi_9049_ = _e4271_;
                                                }
                                                let _e4273_ = phi_9049_;
                                                phi_9108_ = _e4273_;
                                            } else {
                                                if (_e4251_ < -5f) {
                                                    phi_9107_ = -5f;
                                                } else {
                                                    if (_e4251_ > 5f) {
                                                        phi_9106_ = 5f;
                                                    } else {
                                                        if _e4254_ {
                                                            phi_9100_ = true;
                                                        } else {
                                                            phi_9100_ = (_e4253_ == 0u);
                                                        }
                                                        let _e4259_ = phi_9100_;
                                                        phi_9106_ = bitcast<f32>(select(_e4252_, 0u, _e4259_));
                                                    }
                                                    let _e4263_ = phi_9106_;
                                                    phi_9107_ = _e4263_;
                                                }
                                                let _e4265_ = phi_9107_;
                                                phi_9108_ = _e4265_;
                                            }
                                            let _e4275_ = phi_9108_;
                                            switch bitcast<i32>(_e4182_) {
                                                case 0: {
                                                    phi_9119_ = _e172_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_9119_ = _e172_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_9119_ = _e172_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_9119_ = _e172_.w;
                                                    break;
                                                }
                                            }
                                            let _e4282_ = phi_9119_;
                                            let _e4283_ = bitcast<u32>(_e4282_);
                                            let _e4284_ = (_e4283_ & 2139095040u);
                                            let _e4285_ = (_e4284_ == 2139095040u);
                                            if _e4285_ {
                                                if ((_e4283_ & 2147483647u) > 2139095040u) {
                                                    phi_9186_ = 0f;
                                                } else {
                                                    if ((_e4283_ & 2147483648u) == 0u) {
                                                        phi_9185_ = 5f;
                                                    } else {
                                                        phi_9185_ = -5f;
                                                    }
                                                    let _e4302_ = phi_9185_;
                                                    phi_9186_ = _e4302_;
                                                }
                                                let _e4304_ = phi_9186_;
                                                phi_9245_ = _e4304_;
                                            } else {
                                                if (_e4282_ < -5f) {
                                                    phi_9244_ = -5f;
                                                } else {
                                                    if (_e4282_ > 5f) {
                                                        phi_9243_ = 5f;
                                                    } else {
                                                        if _e4285_ {
                                                            phi_9237_ = true;
                                                        } else {
                                                            phi_9237_ = (_e4284_ == 0u);
                                                        }
                                                        let _e4290_ = phi_9237_;
                                                        phi_9243_ = bitcast<f32>(select(_e4283_, 0u, _e4290_));
                                                    }
                                                    let _e4294_ = phi_9243_;
                                                    phi_9244_ = _e4294_;
                                                }
                                                let _e4296_ = phi_9244_;
                                                phi_9245_ = _e4296_;
                                            }
                                            let _e4306_ = phi_9245_;
                                            switch bitcast<i32>(_e4182_) {
                                                case 0: {
                                                    phi_9256_ = _e179_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_9256_ = _e179_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_9256_ = _e179_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_9256_ = _e179_.w;
                                                    break;
                                                }
                                            }
                                            let _e4313_ = phi_9256_;
                                            let _e4314_ = bitcast<u32>(_e4313_);
                                            let _e4315_ = (_e4314_ & 2139095040u);
                                            let _e4316_ = (_e4315_ == 2139095040u);
                                            if _e4316_ {
                                                if ((_e4314_ & 2147483647u) > 2139095040u) {
                                                    phi_9322_ = 0f;
                                                } else {
                                                    if ((_e4314_ & 2147483648u) == 0u) {
                                                        phi_9321_ = 16f;
                                                    } else {
                                                        phi_9321_ = 0f;
                                                    }
                                                    let _e4333_ = phi_9321_;
                                                    phi_9322_ = _e4333_;
                                                }
                                                let _e4335_ = phi_9322_;
                                                phi_9381_ = _e4335_;
                                            } else {
                                                if (_e4313_ < 0f) {
                                                    phi_9380_ = 0f;
                                                } else {
                                                    if (_e4313_ > 16f) {
                                                        phi_9379_ = 16f;
                                                    } else {
                                                        if _e4316_ {
                                                            phi_9373_ = true;
                                                        } else {
                                                            phi_9373_ = (_e4315_ == 0u);
                                                        }
                                                        let _e4321_ = phi_9373_;
                                                        phi_9379_ = bitcast<f32>(select(_e4314_, 0u, _e4321_));
                                                    }
                                                    let _e4325_ = phi_9379_;
                                                    phi_9380_ = _e4325_;
                                                }
                                                let _e4327_ = phi_9380_;
                                                phi_9381_ = _e4327_;
                                            }
                                            let _e4337_ = phi_9381_;
                                            if _e282_ {
                                                switch bitcast<i32>(_e4182_) {
                                                    case 0: {
                                                        phi_9395_ = _e800_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9395_ = _e800_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9395_ = _e800_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9395_ = _e800_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4344_ = phi_9395_;
                                                phi_9396_ = _e4344_;
                                            } else {
                                                phi_9396_ = 0f;
                                            }
                                            let _e4346_ = phi_9396_;
                                            if _e282_ {
                                                switch bitcast<i32>(_e4182_) {
                                                    case 0: {
                                                        phi_9410_ = _e798_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9410_ = _e798_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9410_ = _e798_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9410_ = _e798_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4353_ = phi_9410_;
                                                phi_9411_ = _e4353_;
                                            } else {
                                                phi_9411_ = 0f;
                                            }
                                            let _e4355_ = phi_9411_;
                                            let _e4356_ = bitcast<u32>(_e4346_);
                                            let _e4357_ = (_e4356_ & 2139095040u);
                                            let _e4358_ = (_e4357_ == 2139095040u);
                                            if _e4358_ {
                                                if ((_e4356_ & 2147483647u) > 2139095040u) {
                                                    phi_9478_ = 0f;
                                                } else {
                                                    if ((_e4356_ & 2147483648u) == 0u) {
                                                        phi_9477_ = 64f;
                                                    } else {
                                                        phi_9477_ = -64f;
                                                    }
                                                    let _e4375_ = phi_9477_;
                                                    phi_9478_ = _e4375_;
                                                }
                                                let _e4377_ = phi_9478_;
                                                phi_9537_ = _e4377_;
                                            } else {
                                                if (_e4346_ < -64f) {
                                                    phi_9536_ = -64f;
                                                } else {
                                                    if (_e4346_ > 64f) {
                                                        phi_9535_ = 64f;
                                                    } else {
                                                        if _e4358_ {
                                                            phi_9529_ = true;
                                                        } else {
                                                            phi_9529_ = (_e4357_ == 0u);
                                                        }
                                                        let _e4363_ = phi_9529_;
                                                        phi_9535_ = bitcast<f32>(select(_e4356_, 0u, _e4363_));
                                                    }
                                                    let _e4367_ = phi_9535_;
                                                    phi_9536_ = _e4367_;
                                                }
                                                let _e4369_ = phi_9536_;
                                                phi_9537_ = _e4369_;
                                            }
                                            let _e4379_ = phi_9537_;
                                            let _e4380_ = bitcast<u32>(_e4355_);
                                            let _e4381_ = (_e4380_ & 2139095040u);
                                            let _e4382_ = (_e4381_ == 2139095040u);
                                            if _e4382_ {
                                                if ((_e4380_ & 2147483647u) > 2139095040u) {
                                                    phi_9604_ = 0f;
                                                } else {
                                                    if ((_e4380_ & 2147483648u) == 0u) {
                                                        phi_9603_ = 64f;
                                                    } else {
                                                        phi_9603_ = -64f;
                                                    }
                                                    let _e4399_ = phi_9603_;
                                                    phi_9604_ = _e4399_;
                                                }
                                                let _e4401_ = phi_9604_;
                                                phi_9663_ = _e4401_;
                                            } else {
                                                if (_e4355_ < -64f) {
                                                    phi_9662_ = -64f;
                                                } else {
                                                    if (_e4355_ > 64f) {
                                                        phi_9661_ = 64f;
                                                    } else {
                                                        if _e4382_ {
                                                            phi_9655_ = true;
                                                        } else {
                                                            phi_9655_ = (_e4381_ == 0u);
                                                        }
                                                        let _e4387_ = phi_9655_;
                                                        phi_9661_ = bitcast<f32>(select(_e4380_, 0u, _e4387_));
                                                    }
                                                    let _e4391_ = phi_9661_;
                                                    phi_9662_ = _e4391_;
                                                }
                                                let _e4393_ = phi_9662_;
                                                phi_9663_ = _e4393_;
                                            }
                                            let _e4403_ = phi_9663_;
                                            let _e4406_ = ((_e4275_ * _e4379_) + (_e4306_ * _e4403_));
                                            let _e4407_ = (_e4406_ >= -5f);
                                            if _e4407_ {
                                                phi_9672_ = (_e4406_ <= 5f);
                                            } else {
                                                phi_9672_ = false;
                                            }
                                            let _e4410_ = phi_9672_;
                                            let _e4411_ = select(-5f, _e4406_, _e4407_);
                                            let _e4413_ = select(5f, _e4411_, (_e4411_ <= 5f));
                                            let _e4415_ = bitcast<u32>((_e4413_ + 12582912f));
                                            let _e4419_ = (_e4413_ - f32((bitcast<i32>(_e4415_) - 1262485504i)));
                                            let _e4434_ = (bitcast<f32>(((_e4415_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e4419_)) * _e4419_)) * _e4419_)) * _e4419_)) * _e4419_)));
                                            let _e4435_ = (_e4213_ * _e4434_);
                                            if (_e4435_ >= 0.00001f) {
                                                phi_9709_ = (_e4435_ <= 64f);
                                            } else {
                                                phi_9709_ = false;
                                            }
                                            let _e4439_ = phi_9709_;
                                            let _e4440_ = bitcast<u32>(_e4435_);
                                            let _e4441_ = (_e4440_ & 2139095040u);
                                            let _e4442_ = (_e4441_ == 2139095040u);
                                            if _e4442_ {
                                                if ((_e4440_ & 2147483647u) > 2139095040u) {
                                                    phi_9775_ = 0.00001f;
                                                } else {
                                                    if ((_e4440_ & 2147483648u) == 0u) {
                                                        phi_9774_ = 64f;
                                                    } else {
                                                        phi_9774_ = 0.00001f;
                                                    }
                                                    let _e4459_ = phi_9774_;
                                                    phi_9775_ = _e4459_;
                                                }
                                                let _e4461_ = phi_9775_;
                                                phi_9834_ = _e4461_;
                                            } else {
                                                if (_e4435_ < 0.00001f) {
                                                    phi_9833_ = 0.00001f;
                                                } else {
                                                    if (_e4435_ > 64f) {
                                                        phi_9832_ = 64f;
                                                    } else {
                                                        if _e4442_ {
                                                            phi_9826_ = true;
                                                        } else {
                                                            phi_9826_ = (_e4441_ == 0u);
                                                        }
                                                        let _e4447_ = phi_9826_;
                                                        phi_9832_ = bitcast<f32>(select(_e4440_, 0u, _e4447_));
                                                    }
                                                    let _e4451_ = phi_9832_;
                                                    phi_9833_ = _e4451_;
                                                }
                                                let _e4453_ = phi_9833_;
                                                phi_9834_ = _e4453_;
                                            }
                                            let _e4463_ = phi_9834_;
                                            let _e4464_ = (_e4379_ > 0f);
                                            let _e4465_ = select(0f, _e4379_, _e4464_);
                                            let _e4467_ = (_e4244_ + (_e4337_ * _e4465_));
                                            if (_e4467_ >= 0f) {
                                                phi_9847_ = (_e4467_ <= 64f);
                                            } else {
                                                phi_9847_ = false;
                                            }
                                            let _e4471_ = phi_9847_;
                                            let _e4472_ = bitcast<u32>(_e4467_);
                                            let _e4473_ = (_e4472_ & 2139095040u);
                                            let _e4474_ = (_e4473_ == 2139095040u);
                                            if _e4474_ {
                                                if ((_e4472_ & 2147483647u) > 2139095040u) {
                                                    phi_9913_ = 0f;
                                                } else {
                                                    if ((_e4472_ & 2147483648u) == 0u) {
                                                        phi_9912_ = 64f;
                                                    } else {
                                                        phi_9912_ = 0f;
                                                    }
                                                    let _e4491_ = phi_9912_;
                                                    phi_9913_ = _e4491_;
                                                }
                                                let _e4493_ = phi_9913_;
                                                phi_9972_ = _e4493_;
                                            } else {
                                                if (_e4467_ < 0f) {
                                                    phi_9971_ = 0f;
                                                } else {
                                                    if (_e4467_ > 64f) {
                                                        phi_9970_ = 64f;
                                                    } else {
                                                        if _e4474_ {
                                                            phi_9964_ = true;
                                                        } else {
                                                            phi_9964_ = (_e4473_ == 0u);
                                                        }
                                                        let _e4479_ = phi_9964_;
                                                        phi_9970_ = bitcast<f32>(select(_e4472_, 0u, _e4479_));
                                                    }
                                                    let _e4483_ = phi_9970_;
                                                    phi_9971_ = _e4483_;
                                                }
                                                let _e4485_ = phi_9971_;
                                                phi_9972_ = _e4485_;
                                            }
                                            let _e4495_ = phi_9972_;
                                            let _e4498_ = (1f + (_e4463_ * (_e4463_ + _e4495_)));
                                            let _e4501_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4498_)));
                                            let _e4505_ = (_e4501_ + (_e4501_ * (1f - (_e4498_ * _e4501_))));
                                            let _e4509_ = (_e4505_ + (_e4505_ * (1f - (_e4498_ * _e4505_))));
                                            let _e4510_ = (_e4463_ * _e4509_);
                                            let _e4511_ = (_e4463_ * _e4510_);
                                            if _e291_ {
                                                switch bitcast<i32>(_e4182_) {
                                                    case 0: {
                                                        phi_10002_ = _e4136_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_10002_ = _e4136_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_10002_ = _e4136_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_10002_ = _e4136_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4518_ = phi_10002_;
                                                switch bitcast<i32>(_e4182_) {
                                                    case 0: {
                                                        phi_10013_ = _e4134_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_10013_ = _e4134_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_10013_ = _e4134_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_10013_ = _e4134_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4525_ = phi_10013_;
                                                switch bitcast<i32>(_e4182_) {
                                                    case 0: {
                                                        phi_10024_ = _e4154_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_10024_ = _e4154_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_10024_ = _e4154_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_10024_ = _e4154_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4532_ = phi_10024_;
                                                let _e4533_ = (_e4510_ + _e4510_);
                                                let _e4536_ = (_e4525_ - (_e4495_ * _e4532_));
                                                let _e4537_ = (_e4518_ - _e4532_);
                                                phi_10043_ = type_24_(((_e4509_ + _e4509_) - 1f), _e4533_, -(_e4533_), (1f - (_e4511_ + _e4511_)), ((_e4509_ * _e4536_) + (_e4510_ * _e4537_)), (_e4537_ - ((_e4510_ * _e4536_) + (_e4511_ * _e4537_))));
                                            } else {
                                                phi_10043_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4551_ = phi_10043_;
                                            let _e4556_ = ((_e129_ * 8u) + (((_e128_ * _e122_) + _e143_) * 16u));
                                            let _e4558_ = (_e4556_ + (_e4180_ * 2u));
                                            let _e4559_ = (_e137_ == 0u);
                                            if _e4559_ {
                                                phi_10074_ = array<f32, 2>(0f, 0f);
                                            } else {
                                                let _e4560_ = (_e4558_ + 1u);
                                                let _e4561_ = (_e4560_ < _e106_);
                                                if _e4561_ {
                                                    if _e4561_ {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e4564_ = tile_adj_boundaries.member[_e4560_];
                                                    phi_10070_ = _e4564_;
                                                } else {
                                                    phi_10070_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4566_ = phi_10070_;
                                                phi_10074_ = array<f32, 2>(_e4566_.z, _e4566_.w);
                                            }
                                            let _e4571_ = phi_10074_;
                                            let _e4572_ = (_e108_ & 255u);
                                            let _e4574_ = (_e4572_ >> bitcast<u32>(1i));
                                            let _e4576_ = ((_e4572_ & 1u) != 0u);
                                            if _e4576_ {
                                                let _e4577_ = (_e4574_ & 127u);
                                                if (_e4577_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4577_] = _e4551_.member;
                                                let _e4582_ = (128u + _e4577_);
                                                if (_e4582_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4582_] = _e4551_.member_1_;
                                                let _e4586_ = (256u + _e4577_);
                                                if (_e4586_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4586_] = _e4551_.member_2_;
                                                let _e4590_ = (384u + _e4577_);
                                                if (_e4590_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4590_] = _e4551_.member_3_;
                                                let _e4594_ = (512u + _e4577_);
                                                if (_e4594_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4594_] = _e4551_.member_4_;
                                                let _e4598_ = (640u + _e4577_);
                                                if (_e4598_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4598_] = _e4551_.member_5_;
                                            }
                                            workgroupBarrier();
                                            if _e4576_ {
                                                phi_10219_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                phi_10220_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                            } else {
                                                let _e4601_ = (_e4574_ & 127u);
                                                if (_e4601_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4604_ = scan_scratch[_e4601_];
                                                let _e4605_ = (128u + _e4601_);
                                                if (_e4605_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4608_ = scan_scratch[_e4605_];
                                                let _e4609_ = (256u + _e4601_);
                                                if (_e4609_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4612_ = scan_scratch[_e4609_];
                                                let _e4613_ = (384u + _e4601_);
                                                if (_e4613_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4616_ = scan_scratch[_e4613_];
                                                let _e4617_ = (512u + _e4601_);
                                                if (_e4617_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4620_ = scan_scratch[_e4617_];
                                                let _e4621_ = (640u + _e4601_);
                                                if (_e4621_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4624_ = scan_scratch[_e4621_];
                                                phi_10219_ = type_24_(((_e4551_.member * _e4604_) + (_e4551_.member_1_ * _e4612_)), ((_e4551_.member * _e4608_) + (_e4551_.member_1_ * _e4616_)), ((_e4551_.member_2_ * _e4604_) + (_e4551_.member_3_ * _e4612_)), ((_e4551_.member_2_ * _e4608_) + (_e4551_.member_3_ * _e4616_)), (((_e4551_.member * _e4620_) + (_e4551_.member_1_ * _e4624_)) + _e4551_.member_4_), (((_e4551_.member_2_ * _e4620_) + (_e4551_.member_3_ * _e4624_)) + _e4551_.member_5_));
                                                phi_10220_ = type_24_(_e4604_, _e4608_, _e4612_, _e4616_, _e4620_, _e4624_);
                                            }
                                            let _e4654_ = phi_10219_;
                                            let _e4656_ = phi_10220_;
                                            workgroupBarrier();
                                            if _e4576_ {
                                            } else {
                                                let _e4657_ = (_e4574_ & 127u);
                                                if (_e4657_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4657_] = _e4654_.member;
                                                let _e4662_ = (128u + _e4657_);
                                                if (_e4662_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4662_] = _e4654_.member_1_;
                                                let _e4666_ = (256u + _e4657_);
                                                if (_e4666_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4666_] = _e4654_.member_2_;
                                                let _e4670_ = (384u + _e4657_);
                                                if (_e4670_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4670_] = _e4654_.member_3_;
                                                let _e4674_ = (512u + _e4657_);
                                                if (_e4674_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4674_] = _e4654_.member_4_;
                                                let _e4678_ = (640u + _e4657_);
                                                if (_e4678_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4678_] = _e4654_.member_5_;
                                            }
                                            workgroupBarrier();
                                            let _e4681_ = (_e4572_ < 128u);
                                            if _e4681_ {
                                                let _e4682_ = (_e4572_ & 127u);
                                                if (_e4682_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4685_ = scan_scratch[_e4682_];
                                                let _e4686_ = (128u + _e4682_);
                                                if (_e4686_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4689_ = scan_scratch[_e4686_];
                                                let _e4690_ = (256u + _e4682_);
                                                if (_e4690_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4693_ = scan_scratch[_e4690_];
                                                let _e4694_ = (384u + _e4682_);
                                                if (_e4694_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4697_ = scan_scratch[_e4694_];
                                                let _e4698_ = (512u + _e4682_);
                                                if (_e4698_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4701_ = scan_scratch[_e4698_];
                                                let _e4702_ = (640u + _e4682_);
                                                if (_e4702_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4705_ = scan_scratch[_e4702_];
                                                phi_10326_ = type_24_(_e4685_, _e4689_, _e4693_, _e4697_, _e4701_, _e4705_);
                                            } else {
                                                phi_10326_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4708_ = phi_10326_;
                                            phi_10328_ = 1u;
                                            phi_10331_ = _e4708_;
                                            loop {
                                                let _e4710_ = phi_10328_;
                                                let _e4712_ = phi_10331_;
                                                let _e4713_ = (_e4710_ < 128u);
                                                if _e4713_ {
                                                    if _e4681_ {
                                                        let _e4714_ = (_e4572_ + _e4710_);
                                                        let _e4715_ = (_e4714_ < 128u);
                                                        if _e4715_ {
                                                            let _e4716_ = (_e4714_ & 127u);
                                                            if (_e4716_ < 1024u) {
                                                            } else {
                                                                phi_19614_ = true;
                                                                break;
                                                            }
                                                            let _e4719_ = scan_scratch[_e4716_];
                                                            let _e4720_ = (128u + _e4716_);
                                                            if (_e4720_ < 1024u) {
                                                            } else {
                                                                phi_19614_ = true;
                                                                break;
                                                            }
                                                            let _e4723_ = scan_scratch[_e4720_];
                                                            let _e4724_ = (256u + _e4716_);
                                                            if (_e4724_ < 1024u) {
                                                            } else {
                                                                phi_19614_ = true;
                                                                break;
                                                            }
                                                            let _e4727_ = scan_scratch[_e4724_];
                                                            let _e4728_ = (384u + _e4716_);
                                                            if (_e4728_ < 1024u) {
                                                            } else {
                                                                phi_19614_ = true;
                                                                break;
                                                            }
                                                            let _e4731_ = scan_scratch[_e4728_];
                                                            let _e4732_ = (512u + _e4716_);
                                                            if (_e4732_ < 1024u) {
                                                            } else {
                                                                phi_19614_ = true;
                                                                break;
                                                            }
                                                            let _e4735_ = scan_scratch[_e4732_];
                                                            let _e4736_ = (640u + _e4716_);
                                                            if (_e4736_ < 1024u) {
                                                            } else {
                                                                phi_19614_ = true;
                                                                break;
                                                            }
                                                            let _e4739_ = scan_scratch[_e4736_];
                                                            phi_10432_ = type_24_(((_e4712_.member * _e4719_) + (_e4712_.member_1_ * _e4727_)), ((_e4712_.member * _e4723_) + (_e4712_.member_1_ * _e4731_)), ((_e4712_.member_2_ * _e4719_) + (_e4712_.member_3_ * _e4727_)), ((_e4712_.member_2_ * _e4723_) + (_e4712_.member_3_ * _e4731_)), (((_e4712_.member * _e4735_) + (_e4712_.member_1_ * _e4739_)) + _e4712_.member_4_), (((_e4712_.member_2_ * _e4735_) + (_e4712_.member_3_ * _e4739_)) + _e4712_.member_5_));
                                                        } else {
                                                            phi_10432_ = type_24_();
                                                        }
                                                        let _e4768_ = phi_10432_;
                                                        phi_10434_ = _e4768_;
                                                        phi_10435_ = select(true, false, _e4715_);
                                                    } else {
                                                        phi_10434_ = type_24_();
                                                        phi_10435_ = true;
                                                    }
                                                    let _e4771_ = phi_10434_;
                                                    let _e4773_ = phi_10435_;
                                                    if _e4773_ {
                                                        phi_10439_ = _e4712_;
                                                    } else {
                                                        phi_10439_ = _e4771_;
                                                    }
                                                    let _e4775_ = phi_10439_;
                                                    workgroupBarrier();
                                                    if _e4681_ {
                                                        let _e4776_ = (_e4572_ & 127u);
                                                        if (_e4776_ < 1024u) {
                                                        } else {
                                                            phi_19614_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4776_] = _e4775_.member;
                                                        let _e4781_ = (128u + _e4776_);
                                                        if (_e4781_ < 1024u) {
                                                        } else {
                                                            phi_19614_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4781_] = _e4775_.member_1_;
                                                        let _e4785_ = (256u + _e4776_);
                                                        if (_e4785_ < 1024u) {
                                                        } else {
                                                            phi_19614_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4785_] = _e4775_.member_2_;
                                                        let _e4789_ = (384u + _e4776_);
                                                        if (_e4789_ < 1024u) {
                                                        } else {
                                                            phi_19614_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4789_] = _e4775_.member_3_;
                                                        let _e4793_ = (512u + _e4776_);
                                                        if (_e4793_ < 1024u) {
                                                        } else {
                                                            phi_19614_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4793_] = _e4775_.member_4_;
                                                        let _e4797_ = (640u + _e4776_);
                                                        if (_e4797_ < 1024u) {
                                                        } else {
                                                            phi_19614_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4797_] = _e4775_.member_5_;
                                                        phi_10492_ = _e4775_;
                                                    } else {
                                                        phi_10492_ = _e4712_;
                                                    }
                                                    let _e4801_ = phi_10492_;
                                                    workgroupBarrier();
                                                    phi_10329_ = (_e4710_ << bitcast<u32>(1i));
                                                    phi_10332_ = _e4801_;
                                                } else {
                                                    phi_10329_ = u32();
                                                    phi_10332_ = type_24_();
                                                }
                                                let _e4805_ = phi_10329_;
                                                let _e4807_ = phi_10332_;
                                                phi_10328_ = _e4805_;
                                                phi_10331_ = _e4807_;
                                                phi_19614_ = _e4156_;
                                                if !(_e4713_) {
                                                    break;
                                                }
                                            }
                                            let _e4810_ = phi_19614_;
                                            phi_20025_ = _e4810_;
                                            if _e4810_ {
                                                break;
                                            }
                                            let _e4811_ = (_e4574_ + 1u);
                                            let _e4812_ = (_e4811_ < 128u);
                                            if _e4812_ {
                                                let _e4813_ = (_e4811_ & 127u);
                                                if (_e4813_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4816_ = scan_scratch[_e4813_];
                                                let _e4817_ = (128u + _e4813_);
                                                if (_e4817_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4820_ = scan_scratch[_e4817_];
                                                let _e4821_ = (256u + _e4813_);
                                                if (_e4821_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4824_ = scan_scratch[_e4821_];
                                                let _e4825_ = (384u + _e4813_);
                                                if (_e4825_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4828_ = scan_scratch[_e4825_];
                                                let _e4829_ = (512u + _e4813_);
                                                if (_e4829_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4832_ = scan_scratch[_e4829_];
                                                let _e4833_ = (640u + _e4813_);
                                                if (_e4833_ < 1024u) {
                                                } else {
                                                    phi_20025_ = true;
                                                    break;
                                                }
                                                let _e4836_ = scan_scratch[_e4833_];
                                                phi_10550_ = type_24_(_e4816_, _e4820_, _e4824_, _e4828_, _e4832_, _e4836_);
                                            } else {
                                                phi_10550_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4839_ = phi_10550_;
                                            if _e4576_ {
                                                phi_10601_ = _e4839_;
                                            } else {
                                                phi_10601_ = type_24_(((_e4656_.member * _e4839_.member) + (_e4656_.member_1_ * _e4839_.member_2_)), ((_e4656_.member * _e4839_.member_1_) + (_e4656_.member_1_ * _e4839_.member_3_)), ((_e4656_.member_2_ * _e4839_.member) + (_e4656_.member_3_ * _e4839_.member_2_)), ((_e4656_.member_2_ * _e4839_.member_1_) + (_e4656_.member_3_ * _e4839_.member_3_)), (((_e4656_.member * _e4839_.member_4_) + (_e4656_.member_1_ * _e4839_.member_5_)) + _e4656_.member_4_), (((_e4656_.member_2_ * _e4839_.member_4_) + (_e4656_.member_3_ * _e4839_.member_5_)) + _e4656_.member_5_));
                                            }
                                            let _e4874_ = phi_10601_;
                                            let _e4876_ = scan_scratch[0];
                                            let _e4878_ = scan_scratch[128];
                                            let _e4880_ = scan_scratch[256];
                                            let _e4882_ = scan_scratch[384];
                                            let _e4884_ = scan_scratch[512];
                                            let _e4886_ = scan_scratch[640];
                                            workgroupBarrier();
                                            if _e4559_ {
                                                if (_e108_ == 0u) {
                                                    let _e5278_ = (_e4558_ < _e106_);
                                                    if _e5278_ {
                                                        if _e5278_ {
                                                        } else {
                                                            phi_20025_ = true;
                                                            break;
                                                        }
                                                        tile_adj_boundaries.member[_e4558_] = vec4<f32>(_e4876_, _e4878_, _e4880_, _e4882_);
                                                    }
                                                    let _e5281_ = (_e4558_ + 1u);
                                                    let _e5283_ = (_e5281_ < _e106_);
                                                    if _e5283_ {
                                                        if _e5283_ {
                                                        } else {
                                                            phi_20025_ = true;
                                                            break;
                                                        }
                                                        tile_adj_boundaries.member[_e5281_] = vec4<f32>(_e4884_, _e4886_, 0f, 0f);
                                                    }
                                                }
                                                phi_10992_ = _e4160_;
                                                phi_10993_ = _e4164_;
                                                phi_10994_ = _e4168_;
                                                phi_10995_ = _e4170_;
                                                phi_10996_ = _e4172_;
                                                phi_10997_ = _e4174_;
                                                phi_10998_ = _e4176_;
                                                phi_10999_ = _e4178_;
                                            } else {
                                                if _e291_ {
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10712_ = _e723_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10712_ = _e723_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10712_ = _e723_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10712_ = _e723_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4909_ = phi_10712_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            let _e4918_ = local_28_;
                                                            phi_10723_ = _e4918_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            let _e4915_ = local_27_;
                                                            phi_10723_ = _e4915_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            let _e4912_ = local_26_;
                                                            phi_10723_ = _e4912_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            let _e4921_ = local_29_;
                                                            phi_10723_ = _e4921_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4924_ = phi_10723_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            let _e4933_ = local_32_;
                                                            phi_10734_ = _e4933_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            let _e4930_ = local_31_;
                                                            phi_10734_ = _e4930_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            let _e4927_ = local_30_;
                                                            phi_10734_ = _e4927_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            let _e4936_ = local_33_;
                                                            phi_10734_ = _e4936_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4939_ = phi_10734_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10745_ = _e4136_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10745_ = _e4136_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10745_ = _e4136_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10745_ = _e4136_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4946_ = phi_10745_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10756_ = _e4134_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10756_ = _e4134_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10756_ = _e4134_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10756_ = _e4134_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4953_ = phi_10756_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10767_ = _e4154_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10767_ = _e4154_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10767_ = _e4154_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10767_ = _e4154_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4960_ = phi_10767_;
                                                    let _e4961_ = (_e4909_ - _e4939_);
                                                    let _e4968_ = ((_e4953_ - (_e4495_ * _e4960_)) + (2f * (((_e4874_.member * _e4571_[0]) + (_e4874_.member_1_ * _e4571_[1])) + _e4874_.member_4_)));
                                                    let _e4971_ = ((_e4946_ - _e4960_) + (2f * (((_e4874_.member_2_ * _e4571_[0]) + (_e4874_.member_3_ * _e4571_[1])) + _e4874_.member_5_)));
                                                    let _e4975_ = (_e4960_ + ((_e4510_ * _e4968_) + (_e4511_ * _e4971_)));
                                                    let _e4980_ = (_e4961_ * _e4971_);
                                                    let _e4982_ = (((_e4961_ * _e4968_) + (_e4924_ * _e4971_)) + (_e4463_ * _e4980_));
                                                    let _e4984_ = ((_e4924_ * _e4968_) + (_e4463_ * _e4982_));
                                                    let _e4986_ = -((_e4509_ * _e4509_));
                                                    let _e5000_ = select(0f, (((_e4510_ * _e4980_) + (_e4509_ * _e4982_)) + ((_e4986_ * ((2f * _e4463_) + _e4495_)) * _e4984_)), _e4439_);
                                                    let _e5001_ = (_e5000_ * _e4434_);
                                                    let _e5002_ = select(0f, ((-(((_e4509_ * _e4924_) + (_e4510_ * _e4961_))) * _e4960_) + ((_e4986_ * _e4463_) * _e4984_)), _e4471_);
                                                    if _e282_ {
                                                        if _e4410_ {
                                                            phi_10825_ = ((_e5000_ * _e4435_) * 0.6931472f);
                                                        } else {
                                                            phi_10825_ = 0f;
                                                        }
                                                        let _e5007_ = phi_10825_;
                                                        if _e4464_ {
                                                            phi_10830_ = (_e5002_ * _e4337_);
                                                        } else {
                                                            phi_10830_ = 0f;
                                                        }
                                                        let _e5010_ = phi_10830_;
                                                        phi_10839_ = type_21_(_e4975_, ((_e5007_ * _e4275_) + _e5010_), (_e5007_ * _e4306_), _e5001_, _e5002_, (_e5007_ * _e4379_), (_e5007_ * _e4403_), (_e5002_ * _e4465_));
                                                    } else {
                                                        phi_10839_ = type_21_(_e4975_, 0f, 0f, _e5001_, _e5002_, 0f, 0f, 0f);
                                                    }
                                                    let _e5019_ = phi_10839_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10859_ = vec4<f32>((_e4168_.x + _e5019_.member), _e4168_.y, _e4168_.z, _e4168_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10859_ = vec4<f32>(_e4168_.x, (_e4168_.y + _e5019_.member), _e4168_.z, _e4168_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10859_ = vec4<f32>(_e4168_.x, _e4168_.y, (_e4168_.z + _e5019_.member), _e4168_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10859_ = vec4<f32>(_e4168_.x, _e4168_.y, _e4168_.z, (_e4168_.w + _e5019_.member));
                                                            break;
                                                        }
                                                    }
                                                    let _e5051_ = phi_10859_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10871_ = vec4<f32>(_e5019_.member_1_, _e4164_.y, _e4164_.z, _e4164_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10871_ = vec4<f32>(_e4164_.x, _e5019_.member_1_, _e4164_.z, _e4164_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10871_ = vec4<f32>(_e4164_.x, _e4164_.y, _e5019_.member_1_, _e4164_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10871_ = vec4<f32>(_e4164_.x, _e4164_.y, _e4164_.z, _e5019_.member_1_);
                                                            break;
                                                        }
                                                    }
                                                    let _e5075_ = phi_10871_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10883_ = vec4<f32>(_e5019_.member_2_, _e4160_.y, _e4160_.z, _e4160_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10883_ = vec4<f32>(_e4160_.x, _e5019_.member_2_, _e4160_.z, _e4160_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10883_ = vec4<f32>(_e4160_.x, _e4160_.y, _e5019_.member_2_, _e4160_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10883_ = vec4<f32>(_e4160_.x, _e4160_.y, _e4160_.z, _e5019_.member_2_);
                                                            break;
                                                        }
                                                    }
                                                    let _e5099_ = phi_10883_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10903_ = vec4<f32>((_e4178_.x + _e5019_.member_3_), _e4178_.y, _e4178_.z, _e4178_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10903_ = vec4<f32>(_e4178_.x, (_e4178_.y + _e5019_.member_3_), _e4178_.z, _e4178_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10903_ = vec4<f32>(_e4178_.x, _e4178_.y, (_e4178_.z + _e5019_.member_3_), _e4178_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10903_ = vec4<f32>(_e4178_.x, _e4178_.y, _e4178_.z, (_e4178_.w + _e5019_.member_3_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5131_ = phi_10903_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10923_ = vec4<f32>((_e4176_.x + _e5019_.member_4_), _e4176_.y, _e4176_.z, _e4176_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10923_ = vec4<f32>(_e4176_.x, (_e4176_.y + _e5019_.member_4_), _e4176_.z, _e4176_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10923_ = vec4<f32>(_e4176_.x, _e4176_.y, (_e4176_.z + _e5019_.member_4_), _e4176_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10923_ = vec4<f32>(_e4176_.x, _e4176_.y, _e4176_.z, (_e4176_.w + _e5019_.member_4_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5163_ = phi_10923_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10943_ = vec4<f32>((_e4174_.x + _e5019_.member_5_), _e4174_.y, _e4174_.z, _e4174_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10943_ = vec4<f32>(_e4174_.x, (_e4174_.y + _e5019_.member_5_), _e4174_.z, _e4174_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10943_ = vec4<f32>(_e4174_.x, _e4174_.y, (_e4174_.z + _e5019_.member_5_), _e4174_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10943_ = vec4<f32>(_e4174_.x, _e4174_.y, _e4174_.z, (_e4174_.w + _e5019_.member_5_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5195_ = phi_10943_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10963_ = vec4<f32>((_e4172_.x + _e5019_.member_6_), _e4172_.y, _e4172_.z, _e4172_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10963_ = vec4<f32>(_e4172_.x, (_e4172_.y + _e5019_.member_6_), _e4172_.z, _e4172_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10963_ = vec4<f32>(_e4172_.x, _e4172_.y, (_e4172_.z + _e5019_.member_6_), _e4172_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10963_ = vec4<f32>(_e4172_.x, _e4172_.y, _e4172_.z, (_e4172_.w + _e5019_.member_6_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5227_ = phi_10963_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10983_ = vec4<f32>((_e4170_.x + _e5019_.member_7_), _e4170_.y, _e4170_.z, _e4170_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10983_ = vec4<f32>(_e4170_.x, (_e4170_.y + _e5019_.member_7_), _e4170_.z, _e4170_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10983_ = vec4<f32>(_e4170_.x, _e4170_.y, (_e4170_.z + _e5019_.member_7_), _e4170_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10983_ = vec4<f32>(_e4170_.x, _e4170_.y, _e4170_.z, (_e4170_.w + _e5019_.member_7_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5259_ = phi_10983_;
                                                    phi_10984_ = _e5099_;
                                                    phi_10985_ = _e5075_;
                                                    phi_10986_ = _e5051_;
                                                    phi_10987_ = _e5259_;
                                                    phi_10988_ = _e5227_;
                                                    phi_10989_ = _e5195_;
                                                    phi_10990_ = _e5163_;
                                                    phi_10991_ = _e5131_;
                                                } else {
                                                    phi_10984_ = _e4160_;
                                                    phi_10985_ = _e4164_;
                                                    phi_10986_ = _e4168_;
                                                    phi_10987_ = _e4170_;
                                                    phi_10988_ = _e4172_;
                                                    phi_10989_ = _e4174_;
                                                    phi_10990_ = _e4176_;
                                                    phi_10991_ = _e4178_;
                                                }
                                                let _e5261_ = phi_10984_;
                                                let _e5263_ = phi_10985_;
                                                let _e5265_ = phi_10986_;
                                                let _e5267_ = phi_10987_;
                                                let _e5269_ = phi_10988_;
                                                let _e5271_ = phi_10989_;
                                                let _e5273_ = phi_10990_;
                                                let _e5275_ = phi_10991_;
                                                phi_10992_ = _e5261_;
                                                phi_10993_ = _e5263_;
                                                phi_10994_ = _e5265_;
                                                phi_10995_ = _e5267_;
                                                phi_10996_ = _e5269_;
                                                phi_10997_ = _e5271_;
                                                phi_10998_ = _e5273_;
                                                phi_10999_ = _e5275_;
                                            }
                                            let _e5287_ = phi_10992_;
                                            let _e5289_ = phi_10993_;
                                            let _e5291_ = phi_10994_;
                                            let _e5293_ = phi_10995_;
                                            let _e5295_ = phi_10996_;
                                            let _e5297_ = phi_10997_;
                                            let _e5299_ = phi_10998_;
                                            let _e5301_ = phi_10999_;
                                            if _e134_ {
                                                phi_20027_ = _e4810_;
                                                phi_12621_ = _e4158_;
                                                phi_12622_ = _e4162_;
                                                phi_12623_ = _e4166_;
                                                phi_12624_ = _e5293_;
                                                phi_12625_ = _e5295_;
                                                phi_12626_ = _e5297_;
                                                phi_12627_ = _e5299_;
                                                phi_12628_ = _e5301_;
                                            } else {
                                                if _e282_ {
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_11016_ = _e799_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11016_ = _e799_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11016_ = _e799_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11016_ = _e799_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5308_ = phi_11016_;
                                                    phi_11017_ = _e5308_;
                                                } else {
                                                    phi_11017_ = 0f;
                                                }
                                                let _e5310_ = phi_11017_;
                                                if _e282_ {
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_11031_ = _e797_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11031_ = _e797_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11031_ = _e797_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11031_ = _e797_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5317_ = phi_11031_;
                                                    phi_11032_ = _e5317_;
                                                } else {
                                                    phi_11032_ = 0f;
                                                }
                                                let _e5319_ = phi_11032_;
                                                let _e5320_ = bitcast<u32>(_e5310_);
                                                let _e5321_ = (_e5320_ & 2139095040u);
                                                let _e5322_ = (_e5321_ == 2139095040u);
                                                if _e5322_ {
                                                    if ((_e5320_ & 2147483647u) > 2139095040u) {
                                                        phi_11099_ = 0f;
                                                    } else {
                                                        if ((_e5320_ & 2147483648u) == 0u) {
                                                            phi_11098_ = 64f;
                                                        } else {
                                                            phi_11098_ = -64f;
                                                        }
                                                        let _e5339_ = phi_11098_;
                                                        phi_11099_ = _e5339_;
                                                    }
                                                    let _e5341_ = phi_11099_;
                                                    phi_11158_ = _e5341_;
                                                } else {
                                                    if (_e5310_ < -64f) {
                                                        phi_11157_ = -64f;
                                                    } else {
                                                        if (_e5310_ > 64f) {
                                                            phi_11156_ = 64f;
                                                        } else {
                                                            if _e5322_ {
                                                                phi_11150_ = true;
                                                            } else {
                                                                phi_11150_ = (_e5321_ == 0u);
                                                            }
                                                            let _e5327_ = phi_11150_;
                                                            phi_11156_ = bitcast<f32>(select(_e5320_, 0u, _e5327_));
                                                        }
                                                        let _e5331_ = phi_11156_;
                                                        phi_11157_ = _e5331_;
                                                    }
                                                    let _e5333_ = phi_11157_;
                                                    phi_11158_ = _e5333_;
                                                }
                                                let _e5343_ = phi_11158_;
                                                let _e5344_ = bitcast<u32>(_e5319_);
                                                let _e5345_ = (_e5344_ & 2139095040u);
                                                let _e5346_ = (_e5345_ == 2139095040u);
                                                if _e5346_ {
                                                    if ((_e5344_ & 2147483647u) > 2139095040u) {
                                                        phi_11225_ = 0f;
                                                    } else {
                                                        if ((_e5344_ & 2147483648u) == 0u) {
                                                            phi_11224_ = 64f;
                                                        } else {
                                                            phi_11224_ = -64f;
                                                        }
                                                        let _e5363_ = phi_11224_;
                                                        phi_11225_ = _e5363_;
                                                    }
                                                    let _e5365_ = phi_11225_;
                                                    phi_11284_ = _e5365_;
                                                } else {
                                                    if (_e5319_ < -64f) {
                                                        phi_11283_ = -64f;
                                                    } else {
                                                        if (_e5319_ > 64f) {
                                                            phi_11282_ = 64f;
                                                        } else {
                                                            if _e5346_ {
                                                                phi_11276_ = true;
                                                            } else {
                                                                phi_11276_ = (_e5345_ == 0u);
                                                            }
                                                            let _e5351_ = phi_11276_;
                                                            phi_11282_ = bitcast<f32>(select(_e5344_, 0u, _e5351_));
                                                        }
                                                        let _e5355_ = phi_11282_;
                                                        phi_11283_ = _e5355_;
                                                    }
                                                    let _e5357_ = phi_11283_;
                                                    phi_11284_ = _e5357_;
                                                }
                                                let _e5367_ = phi_11284_;
                                                let _e5370_ = ((_e4275_ * _e5343_) + (_e4306_ * _e5367_));
                                                let _e5371_ = (_e5370_ >= -5f);
                                                if _e5371_ {
                                                    phi_11293_ = (_e5370_ <= 5f);
                                                } else {
                                                    phi_11293_ = false;
                                                }
                                                let _e5374_ = phi_11293_;
                                                let _e5375_ = select(-5f, _e5370_, _e5371_);
                                                let _e5377_ = select(5f, _e5375_, (_e5375_ <= 5f));
                                                let _e5379_ = bitcast<u32>((_e5377_ + 12582912f));
                                                let _e5383_ = (_e5377_ - f32((bitcast<i32>(_e5379_) - 1262485504i)));
                                                let _e5398_ = (bitcast<f32>(((_e5379_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e5383_)) * _e5383_)) * _e5383_)) * _e5383_)) * _e5383_)));
                                                let _e5399_ = (_e4213_ * _e5398_);
                                                if (_e5399_ >= 0.00001f) {
                                                    phi_11330_ = (_e5399_ <= 64f);
                                                } else {
                                                    phi_11330_ = false;
                                                }
                                                let _e5403_ = phi_11330_;
                                                let _e5404_ = bitcast<u32>(_e5399_);
                                                let _e5405_ = (_e5404_ & 2139095040u);
                                                let _e5406_ = (_e5405_ == 2139095040u);
                                                if _e5406_ {
                                                    if ((_e5404_ & 2147483647u) > 2139095040u) {
                                                        phi_11396_ = 0.00001f;
                                                    } else {
                                                        if ((_e5404_ & 2147483648u) == 0u) {
                                                            phi_11395_ = 64f;
                                                        } else {
                                                            phi_11395_ = 0.00001f;
                                                        }
                                                        let _e5423_ = phi_11395_;
                                                        phi_11396_ = _e5423_;
                                                    }
                                                    let _e5425_ = phi_11396_;
                                                    phi_11455_ = _e5425_;
                                                } else {
                                                    if (_e5399_ < 0.00001f) {
                                                        phi_11454_ = 0.00001f;
                                                    } else {
                                                        if (_e5399_ > 64f) {
                                                            phi_11453_ = 64f;
                                                        } else {
                                                            if _e5406_ {
                                                                phi_11447_ = true;
                                                            } else {
                                                                phi_11447_ = (_e5405_ == 0u);
                                                            }
                                                            let _e5411_ = phi_11447_;
                                                            phi_11453_ = bitcast<f32>(select(_e5404_, 0u, _e5411_));
                                                        }
                                                        let _e5415_ = phi_11453_;
                                                        phi_11454_ = _e5415_;
                                                    }
                                                    let _e5417_ = phi_11454_;
                                                    phi_11455_ = _e5417_;
                                                }
                                                let _e5427_ = phi_11455_;
                                                let _e5428_ = (_e5343_ > 0f);
                                                let _e5429_ = select(0f, _e5343_, _e5428_);
                                                let _e5431_ = (_e4244_ + (_e4337_ * _e5429_));
                                                if (_e5431_ >= 0f) {
                                                    phi_11468_ = (_e5431_ <= 64f);
                                                } else {
                                                    phi_11468_ = false;
                                                }
                                                let _e5435_ = phi_11468_;
                                                let _e5436_ = bitcast<u32>(_e5431_);
                                                let _e5437_ = (_e5436_ & 2139095040u);
                                                let _e5438_ = (_e5437_ == 2139095040u);
                                                if _e5438_ {
                                                    if ((_e5436_ & 2147483647u) > 2139095040u) {
                                                        phi_11534_ = 0f;
                                                    } else {
                                                        if ((_e5436_ & 2147483648u) == 0u) {
                                                            phi_11533_ = 64f;
                                                        } else {
                                                            phi_11533_ = 0f;
                                                        }
                                                        let _e5455_ = phi_11533_;
                                                        phi_11534_ = _e5455_;
                                                    }
                                                    let _e5457_ = phi_11534_;
                                                    phi_11593_ = _e5457_;
                                                } else {
                                                    if (_e5431_ < 0f) {
                                                        phi_11592_ = 0f;
                                                    } else {
                                                        if (_e5431_ > 64f) {
                                                            phi_11591_ = 64f;
                                                        } else {
                                                            if _e5438_ {
                                                                phi_11585_ = true;
                                                            } else {
                                                                phi_11585_ = (_e5437_ == 0u);
                                                            }
                                                            let _e5443_ = phi_11585_;
                                                            phi_11591_ = bitcast<f32>(select(_e5436_, 0u, _e5443_));
                                                        }
                                                        let _e5447_ = phi_11591_;
                                                        phi_11592_ = _e5447_;
                                                    }
                                                    let _e5449_ = phi_11592_;
                                                    phi_11593_ = _e5449_;
                                                }
                                                let _e5459_ = phi_11593_;
                                                let _e5462_ = (1f + (_e5427_ * (_e5427_ + _e5459_)));
                                                let _e5465_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5462_)));
                                                let _e5469_ = (_e5465_ + (_e5465_ * (1f - (_e5462_ * _e5465_))));
                                                let _e5473_ = (_e5469_ + (_e5469_ * (1f - (_e5462_ * _e5469_))));
                                                let _e5474_ = (_e5427_ * _e5473_);
                                                let _e5475_ = (_e5427_ * _e5474_);
                                                if _e291_ {
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_11623_ = _e4132_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11623_ = _e4132_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11623_ = _e4132_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11623_ = _e4132_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5482_ = phi_11623_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_11634_ = _e4130_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11634_ = _e4130_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11634_ = _e4130_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11634_ = _e4130_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5489_ = phi_11634_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_11645_ = _e4152_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11645_ = _e4152_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11645_ = _e4152_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11645_ = _e4152_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5496_ = phi_11645_;
                                                    let _e5497_ = (_e5474_ + _e5474_);
                                                    let _e5500_ = (_e5489_ - (_e5459_ * _e5496_));
                                                    let _e5501_ = (_e5482_ - _e5496_);
                                                    phi_11664_ = type_24_(((_e5473_ + _e5473_) - 1f), _e5497_, -(_e5497_), (1f - (_e5475_ + _e5475_)), ((_e5473_ * _e5500_) + (_e5474_ * _e5501_)), (_e5501_ - ((_e5474_ * _e5500_) + (_e5475_ * _e5501_))));
                                                } else {
                                                    phi_11664_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5515_ = phi_11664_;
                                                let _e5518_ = (_e4556_ + ((4u + _e4180_) * 2u));
                                                if _e4559_ {
                                                    phi_11695_ = array<f32, 2>(0f, 0f);
                                                } else {
                                                    let _e5519_ = (_e5518_ + 1u);
                                                    let _e5520_ = (_e5519_ < _e106_);
                                                    if _e5520_ {
                                                        if _e5520_ {
                                                        } else {
                                                            phi_20025_ = true;
                                                            break;
                                                        }
                                                        let _e5523_ = tile_adj_boundaries.member[_e5519_];
                                                        phi_11691_ = _e5523_;
                                                    } else {
                                                        phi_11691_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e5525_ = phi_11691_;
                                                    phi_11695_ = array<f32, 2>(_e5525_.z, _e5525_.w);
                                                }
                                                let _e5530_ = phi_11695_;
                                                if _e4576_ {
                                                    let _e5531_ = (_e4574_ & 127u);
                                                    if (_e5531_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5531_] = _e5515_.member;
                                                    let _e5536_ = (128u + _e5531_);
                                                    if (_e5536_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5536_] = _e5515_.member_1_;
                                                    let _e5540_ = (256u + _e5531_);
                                                    if (_e5540_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5540_] = _e5515_.member_2_;
                                                    let _e5544_ = (384u + _e5531_);
                                                    if (_e5544_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5544_] = _e5515_.member_3_;
                                                    let _e5548_ = (512u + _e5531_);
                                                    if (_e5548_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5548_] = _e5515_.member_4_;
                                                    let _e5552_ = (640u + _e5531_);
                                                    if (_e5552_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5552_] = _e5515_.member_5_;
                                                }
                                                workgroupBarrier();
                                                if _e4576_ {
                                                    phi_11840_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    phi_11841_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                } else {
                                                    let _e5555_ = (_e4574_ & 127u);
                                                    if (_e5555_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5558_ = scan_scratch[_e5555_];
                                                    let _e5559_ = (128u + _e5555_);
                                                    if (_e5559_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5562_ = scan_scratch[_e5559_];
                                                    let _e5563_ = (256u + _e5555_);
                                                    if (_e5563_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5566_ = scan_scratch[_e5563_];
                                                    let _e5567_ = (384u + _e5555_);
                                                    if (_e5567_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5570_ = scan_scratch[_e5567_];
                                                    let _e5571_ = (512u + _e5555_);
                                                    if (_e5571_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5574_ = scan_scratch[_e5571_];
                                                    let _e5575_ = (640u + _e5555_);
                                                    if (_e5575_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5578_ = scan_scratch[_e5575_];
                                                    phi_11840_ = type_24_(((_e5515_.member * _e5558_) + (_e5515_.member_1_ * _e5566_)), ((_e5515_.member * _e5562_) + (_e5515_.member_1_ * _e5570_)), ((_e5515_.member_2_ * _e5558_) + (_e5515_.member_3_ * _e5566_)), ((_e5515_.member_2_ * _e5562_) + (_e5515_.member_3_ * _e5570_)), (((_e5515_.member * _e5574_) + (_e5515_.member_1_ * _e5578_)) + _e5515_.member_4_), (((_e5515_.member_2_ * _e5574_) + (_e5515_.member_3_ * _e5578_)) + _e5515_.member_5_));
                                                    phi_11841_ = type_24_(_e5558_, _e5562_, _e5566_, _e5570_, _e5574_, _e5578_);
                                                }
                                                let _e5608_ = phi_11840_;
                                                let _e5610_ = phi_11841_;
                                                workgroupBarrier();
                                                if _e4576_ {
                                                } else {
                                                    let _e5611_ = (_e4574_ & 127u);
                                                    if (_e5611_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5611_] = _e5608_.member;
                                                    let _e5616_ = (128u + _e5611_);
                                                    if (_e5616_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5616_] = _e5608_.member_1_;
                                                    let _e5620_ = (256u + _e5611_);
                                                    if (_e5620_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5620_] = _e5608_.member_2_;
                                                    let _e5624_ = (384u + _e5611_);
                                                    if (_e5624_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5624_] = _e5608_.member_3_;
                                                    let _e5628_ = (512u + _e5611_);
                                                    if (_e5628_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5628_] = _e5608_.member_4_;
                                                    let _e5632_ = (640u + _e5611_);
                                                    if (_e5632_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5632_] = _e5608_.member_5_;
                                                }
                                                workgroupBarrier();
                                                if _e4681_ {
                                                    let _e5635_ = (_e4572_ & 127u);
                                                    if (_e5635_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5638_ = scan_scratch[_e5635_];
                                                    let _e5639_ = (128u + _e5635_);
                                                    if (_e5639_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5642_ = scan_scratch[_e5639_];
                                                    let _e5643_ = (256u + _e5635_);
                                                    if (_e5643_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5646_ = scan_scratch[_e5643_];
                                                    let _e5647_ = (384u + _e5635_);
                                                    if (_e5647_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5650_ = scan_scratch[_e5647_];
                                                    let _e5651_ = (512u + _e5635_);
                                                    if (_e5651_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5654_ = scan_scratch[_e5651_];
                                                    let _e5655_ = (640u + _e5635_);
                                                    if (_e5655_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5658_ = scan_scratch[_e5655_];
                                                    phi_11947_ = type_24_(_e5638_, _e5642_, _e5646_, _e5650_, _e5654_, _e5658_);
                                                } else {
                                                    phi_11947_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5661_ = phi_11947_;
                                                phi_11949_ = 1u;
                                                phi_11952_ = _e5661_;
                                                loop {
                                                    let _e5663_ = phi_11949_;
                                                    let _e5665_ = phi_11952_;
                                                    let _e5666_ = (_e5663_ < 128u);
                                                    if _e5666_ {
                                                        if _e4681_ {
                                                            let _e5667_ = (_e4572_ + _e5663_);
                                                            let _e5668_ = (_e5667_ < 128u);
                                                            if _e5668_ {
                                                                let _e5669_ = (_e5667_ & 127u);
                                                                if (_e5669_ < 1024u) {
                                                                } else {
                                                                    phi_19904_ = true;
                                                                    break;
                                                                }
                                                                let _e5672_ = scan_scratch[_e5669_];
                                                                let _e5673_ = (128u + _e5669_);
                                                                if (_e5673_ < 1024u) {
                                                                } else {
                                                                    phi_19904_ = true;
                                                                    break;
                                                                }
                                                                let _e5676_ = scan_scratch[_e5673_];
                                                                let _e5677_ = (256u + _e5669_);
                                                                if (_e5677_ < 1024u) {
                                                                } else {
                                                                    phi_19904_ = true;
                                                                    break;
                                                                }
                                                                let _e5680_ = scan_scratch[_e5677_];
                                                                let _e5681_ = (384u + _e5669_);
                                                                if (_e5681_ < 1024u) {
                                                                } else {
                                                                    phi_19904_ = true;
                                                                    break;
                                                                }
                                                                let _e5684_ = scan_scratch[_e5681_];
                                                                let _e5685_ = (512u + _e5669_);
                                                                if (_e5685_ < 1024u) {
                                                                } else {
                                                                    phi_19904_ = true;
                                                                    break;
                                                                }
                                                                let _e5688_ = scan_scratch[_e5685_];
                                                                let _e5689_ = (640u + _e5669_);
                                                                if (_e5689_ < 1024u) {
                                                                } else {
                                                                    phi_19904_ = true;
                                                                    break;
                                                                }
                                                                let _e5692_ = scan_scratch[_e5689_];
                                                                phi_12053_ = type_24_(((_e5665_.member * _e5672_) + (_e5665_.member_1_ * _e5680_)), ((_e5665_.member * _e5676_) + (_e5665_.member_1_ * _e5684_)), ((_e5665_.member_2_ * _e5672_) + (_e5665_.member_3_ * _e5680_)), ((_e5665_.member_2_ * _e5676_) + (_e5665_.member_3_ * _e5684_)), (((_e5665_.member * _e5688_) + (_e5665_.member_1_ * _e5692_)) + _e5665_.member_4_), (((_e5665_.member_2_ * _e5688_) + (_e5665_.member_3_ * _e5692_)) + _e5665_.member_5_));
                                                            } else {
                                                                phi_12053_ = type_24_();
                                                            }
                                                            let _e5721_ = phi_12053_;
                                                            phi_12055_ = _e5721_;
                                                            phi_12056_ = select(true, false, _e5668_);
                                                        } else {
                                                            phi_12055_ = type_24_();
                                                            phi_12056_ = true;
                                                        }
                                                        let _e5724_ = phi_12055_;
                                                        let _e5726_ = phi_12056_;
                                                        if _e5726_ {
                                                            phi_12060_ = _e5665_;
                                                        } else {
                                                            phi_12060_ = _e5724_;
                                                        }
                                                        let _e5728_ = phi_12060_;
                                                        workgroupBarrier();
                                                        if _e4681_ {
                                                            let _e5729_ = (_e4572_ & 127u);
                                                            if (_e5729_ < 1024u) {
                                                            } else {
                                                                phi_19904_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5729_] = _e5728_.member;
                                                            let _e5734_ = (128u + _e5729_);
                                                            if (_e5734_ < 1024u) {
                                                            } else {
                                                                phi_19904_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5734_] = _e5728_.member_1_;
                                                            let _e5738_ = (256u + _e5729_);
                                                            if (_e5738_ < 1024u) {
                                                            } else {
                                                                phi_19904_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5738_] = _e5728_.member_2_;
                                                            let _e5742_ = (384u + _e5729_);
                                                            if (_e5742_ < 1024u) {
                                                            } else {
                                                                phi_19904_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5742_] = _e5728_.member_3_;
                                                            let _e5746_ = (512u + _e5729_);
                                                            if (_e5746_ < 1024u) {
                                                            } else {
                                                                phi_19904_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5746_] = _e5728_.member_4_;
                                                            let _e5750_ = (640u + _e5729_);
                                                            if (_e5750_ < 1024u) {
                                                            } else {
                                                                phi_19904_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5750_] = _e5728_.member_5_;
                                                            phi_12113_ = _e5728_;
                                                        } else {
                                                            phi_12113_ = _e5665_;
                                                        }
                                                        let _e5754_ = phi_12113_;
                                                        workgroupBarrier();
                                                        phi_11950_ = (_e5663_ << bitcast<u32>(1i));
                                                        phi_11953_ = _e5754_;
                                                    } else {
                                                        phi_11950_ = u32();
                                                        phi_11953_ = type_24_();
                                                    }
                                                    let _e5758_ = phi_11950_;
                                                    let _e5760_ = phi_11953_;
                                                    phi_11949_ = _e5758_;
                                                    phi_11952_ = _e5760_;
                                                    phi_19904_ = _e4810_;
                                                    if !(_e5666_) {
                                                        break;
                                                    }
                                                }
                                                let _e5763_ = phi_19904_;
                                                phi_20025_ = _e5763_;
                                                if _e5763_ {
                                                    break;
                                                }
                                                if _e4812_ {
                                                    let _e5764_ = (_e4811_ & 127u);
                                                    if (_e5764_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5767_ = scan_scratch[_e5764_];
                                                    let _e5768_ = (128u + _e5764_);
                                                    if (_e5768_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5771_ = scan_scratch[_e5768_];
                                                    let _e5772_ = (256u + _e5764_);
                                                    if (_e5772_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5775_ = scan_scratch[_e5772_];
                                                    let _e5776_ = (384u + _e5764_);
                                                    if (_e5776_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5779_ = scan_scratch[_e5776_];
                                                    let _e5780_ = (512u + _e5764_);
                                                    if (_e5780_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5783_ = scan_scratch[_e5780_];
                                                    let _e5784_ = (640u + _e5764_);
                                                    if (_e5784_ < 1024u) {
                                                    } else {
                                                        phi_20025_ = true;
                                                        break;
                                                    }
                                                    let _e5787_ = scan_scratch[_e5784_];
                                                    phi_12171_ = type_24_(_e5767_, _e5771_, _e5775_, _e5779_, _e5783_, _e5787_);
                                                } else {
                                                    phi_12171_ = type_24_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5790_ = phi_12171_;
                                                if _e4576_ {
                                                    phi_12222_ = _e5790_;
                                                } else {
                                                    phi_12222_ = type_24_(((_e5610_.member * _e5790_.member) + (_e5610_.member_1_ * _e5790_.member_2_)), ((_e5610_.member * _e5790_.member_1_) + (_e5610_.member_1_ * _e5790_.member_3_)), ((_e5610_.member_2_ * _e5790_.member) + (_e5610_.member_3_ * _e5790_.member_2_)), ((_e5610_.member_2_ * _e5790_.member_1_) + (_e5610_.member_3_ * _e5790_.member_3_)), (((_e5610_.member * _e5790_.member_4_) + (_e5610_.member_1_ * _e5790_.member_5_)) + _e5610_.member_4_), (((_e5610_.member_2_ * _e5790_.member_4_) + (_e5610_.member_3_ * _e5790_.member_5_)) + _e5610_.member_5_));
                                                }
                                                let _e5825_ = phi_12222_;
                                                let _e5826_ = scan_scratch[0];
                                                let _e5827_ = scan_scratch[128];
                                                let _e5828_ = scan_scratch[256];
                                                let _e5829_ = scan_scratch[384];
                                                let _e5830_ = scan_scratch[512];
                                                let _e5831_ = scan_scratch[640];
                                                workgroupBarrier();
                                                if _e4559_ {
                                                    if (_e108_ == 0u) {
                                                        let _e6223_ = (_e5518_ < _e106_);
                                                        if _e6223_ {
                                                            if _e6223_ {
                                                            } else {
                                                                phi_20025_ = true;
                                                                break;
                                                            }
                                                            tile_adj_boundaries.member[_e5518_] = vec4<f32>(_e5826_, _e5827_, _e5828_, _e5829_);
                                                        }
                                                        let _e6226_ = (_e5518_ + 1u);
                                                        let _e6228_ = (_e6226_ < _e106_);
                                                        if _e6228_ {
                                                            if _e6228_ {
                                                            } else {
                                                                phi_20025_ = true;
                                                                break;
                                                            }
                                                            tile_adj_boundaries.member[_e6226_] = vec4<f32>(_e5830_, _e5831_, 0f, 0f);
                                                        }
                                                    }
                                                    phi_12613_ = _e4158_;
                                                    phi_12614_ = _e4162_;
                                                    phi_12615_ = _e4166_;
                                                    phi_12616_ = _e5293_;
                                                    phi_12617_ = _e5295_;
                                                    phi_12618_ = _e5297_;
                                                    phi_12619_ = _e5299_;
                                                    phi_12620_ = _e5301_;
                                                } else {
                                                    if _e291_ {
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12333_ = _e721_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12333_ = _e721_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12333_ = _e721_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12333_ = _e721_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5854_ = phi_12333_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                let _e5863_ = local_36_;
                                                                phi_12344_ = _e5863_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                let _e5860_ = local_35_;
                                                                phi_12344_ = _e5860_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                let _e5857_ = local_34_;
                                                                phi_12344_ = _e5857_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                let _e5866_ = local_37_;
                                                                phi_12344_ = _e5866_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5869_ = phi_12344_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                let _e5878_ = local_40_;
                                                                phi_12355_ = _e5878_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                let _e5875_ = local_39_;
                                                                phi_12355_ = _e5875_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                let _e5872_ = local_38_;
                                                                phi_12355_ = _e5872_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                let _e5881_ = local_41_;
                                                                phi_12355_ = _e5881_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5884_ = phi_12355_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12366_ = _e4132_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12366_ = _e4132_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12366_ = _e4132_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12366_ = _e4132_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5891_ = phi_12366_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12377_ = _e4130_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12377_ = _e4130_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12377_ = _e4130_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12377_ = _e4130_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5898_ = phi_12377_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12388_ = _e4152_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12388_ = _e4152_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12388_ = _e4152_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12388_ = _e4152_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5905_ = phi_12388_;
                                                        let _e5906_ = (_e5854_ - _e5884_);
                                                        let _e5913_ = ((_e5898_ - (_e5459_ * _e5905_)) + (2f * (((_e5825_.member * _e5530_[0]) + (_e5825_.member_1_ * _e5530_[1])) + _e5825_.member_4_)));
                                                        let _e5916_ = ((_e5891_ - _e5905_) + (2f * (((_e5825_.member_2_ * _e5530_[0]) + (_e5825_.member_3_ * _e5530_[1])) + _e5825_.member_5_)));
                                                        let _e5920_ = (_e5905_ + ((_e5474_ * _e5913_) + (_e5475_ * _e5916_)));
                                                        let _e5925_ = (_e5906_ * _e5916_);
                                                        let _e5927_ = (((_e5906_ * _e5913_) + (_e5869_ * _e5916_)) + (_e5427_ * _e5925_));
                                                        let _e5929_ = ((_e5869_ * _e5913_) + (_e5427_ * _e5927_));
                                                        let _e5931_ = -((_e5473_ * _e5473_));
                                                        let _e5945_ = select(0f, (((_e5474_ * _e5925_) + (_e5473_ * _e5927_)) + ((_e5931_ * ((2f * _e5427_) + _e5459_)) * _e5929_)), _e5403_);
                                                        let _e5946_ = (_e5945_ * _e5398_);
                                                        let _e5947_ = select(0f, ((-(((_e5473_ * _e5869_) + (_e5474_ * _e5906_))) * _e5905_) + ((_e5931_ * _e5427_) * _e5929_)), _e5435_);
                                                        if _e282_ {
                                                            if _e5374_ {
                                                                phi_12446_ = ((_e5945_ * _e5399_) * 0.6931472f);
                                                            } else {
                                                                phi_12446_ = 0f;
                                                            }
                                                            let _e5952_ = phi_12446_;
                                                            if _e5428_ {
                                                                phi_12451_ = (_e5947_ * _e4337_);
                                                            } else {
                                                                phi_12451_ = 0f;
                                                            }
                                                            let _e5955_ = phi_12451_;
                                                            phi_12460_ = type_21_(_e5920_, ((_e5952_ * _e4275_) + _e5955_), (_e5952_ * _e4306_), _e5946_, _e5947_, (_e5952_ * _e5343_), (_e5952_ * _e5367_), (_e5947_ * _e5429_));
                                                        } else {
                                                            phi_12460_ = type_21_(_e5920_, 0f, 0f, _e5946_, _e5947_, 0f, 0f, 0f);
                                                        }
                                                        let _e5964_ = phi_12460_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12480_ = vec4<f32>((_e4166_.x + _e5964_.member), _e4166_.y, _e4166_.z, _e4166_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12480_ = vec4<f32>(_e4166_.x, (_e4166_.y + _e5964_.member), _e4166_.z, _e4166_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12480_ = vec4<f32>(_e4166_.x, _e4166_.y, (_e4166_.z + _e5964_.member), _e4166_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12480_ = vec4<f32>(_e4166_.x, _e4166_.y, _e4166_.z, (_e4166_.w + _e5964_.member));
                                                                break;
                                                            }
                                                        }
                                                        let _e5996_ = phi_12480_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12492_ = vec4<f32>(_e5964_.member_1_, _e4162_.y, _e4162_.z, _e4162_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12492_ = vec4<f32>(_e4162_.x, _e5964_.member_1_, _e4162_.z, _e4162_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12492_ = vec4<f32>(_e4162_.x, _e4162_.y, _e5964_.member_1_, _e4162_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12492_ = vec4<f32>(_e4162_.x, _e4162_.y, _e4162_.z, _e5964_.member_1_);
                                                                break;
                                                            }
                                                        }
                                                        let _e6020_ = phi_12492_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12504_ = vec4<f32>(_e5964_.member_2_, _e4158_.y, _e4158_.z, _e4158_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12504_ = vec4<f32>(_e4158_.x, _e5964_.member_2_, _e4158_.z, _e4158_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12504_ = vec4<f32>(_e4158_.x, _e4158_.y, _e5964_.member_2_, _e4158_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12504_ = vec4<f32>(_e4158_.x, _e4158_.y, _e4158_.z, _e5964_.member_2_);
                                                                break;
                                                            }
                                                        }
                                                        let _e6044_ = phi_12504_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12524_ = vec4<f32>((_e5301_.x + _e5964_.member_3_), _e5301_.y, _e5301_.z, _e5301_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12524_ = vec4<f32>(_e5301_.x, (_e5301_.y + _e5964_.member_3_), _e5301_.z, _e5301_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12524_ = vec4<f32>(_e5301_.x, _e5301_.y, (_e5301_.z + _e5964_.member_3_), _e5301_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12524_ = vec4<f32>(_e5301_.x, _e5301_.y, _e5301_.z, (_e5301_.w + _e5964_.member_3_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6076_ = phi_12524_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12544_ = vec4<f32>((_e5299_.x + _e5964_.member_4_), _e5299_.y, _e5299_.z, _e5299_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12544_ = vec4<f32>(_e5299_.x, (_e5299_.y + _e5964_.member_4_), _e5299_.z, _e5299_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12544_ = vec4<f32>(_e5299_.x, _e5299_.y, (_e5299_.z + _e5964_.member_4_), _e5299_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12544_ = vec4<f32>(_e5299_.x, _e5299_.y, _e5299_.z, (_e5299_.w + _e5964_.member_4_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6108_ = phi_12544_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12564_ = vec4<f32>((_e5297_.x + _e5964_.member_5_), _e5297_.y, _e5297_.z, _e5297_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12564_ = vec4<f32>(_e5297_.x, (_e5297_.y + _e5964_.member_5_), _e5297_.z, _e5297_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12564_ = vec4<f32>(_e5297_.x, _e5297_.y, (_e5297_.z + _e5964_.member_5_), _e5297_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12564_ = vec4<f32>(_e5297_.x, _e5297_.y, _e5297_.z, (_e5297_.w + _e5964_.member_5_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6140_ = phi_12564_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12584_ = vec4<f32>((_e5295_.x + _e5964_.member_6_), _e5295_.y, _e5295_.z, _e5295_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12584_ = vec4<f32>(_e5295_.x, (_e5295_.y + _e5964_.member_6_), _e5295_.z, _e5295_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12584_ = vec4<f32>(_e5295_.x, _e5295_.y, (_e5295_.z + _e5964_.member_6_), _e5295_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12584_ = vec4<f32>(_e5295_.x, _e5295_.y, _e5295_.z, (_e5295_.w + _e5964_.member_6_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6172_ = phi_12584_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12604_ = vec4<f32>((_e5293_.x + _e5964_.member_7_), _e5293_.y, _e5293_.z, _e5293_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12604_ = vec4<f32>(_e5293_.x, (_e5293_.y + _e5964_.member_7_), _e5293_.z, _e5293_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12604_ = vec4<f32>(_e5293_.x, _e5293_.y, (_e5293_.z + _e5964_.member_7_), _e5293_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12604_ = vec4<f32>(_e5293_.x, _e5293_.y, _e5293_.z, (_e5293_.w + _e5964_.member_7_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6204_ = phi_12604_;
                                                        phi_12605_ = _e6044_;
                                                        phi_12606_ = _e6020_;
                                                        phi_12607_ = _e5996_;
                                                        phi_12608_ = _e6204_;
                                                        phi_12609_ = _e6172_;
                                                        phi_12610_ = _e6140_;
                                                        phi_12611_ = _e6108_;
                                                        phi_12612_ = _e6076_;
                                                    } else {
                                                        phi_12605_ = _e4158_;
                                                        phi_12606_ = _e4162_;
                                                        phi_12607_ = _e4166_;
                                                        phi_12608_ = _e5293_;
                                                        phi_12609_ = _e5295_;
                                                        phi_12610_ = _e5297_;
                                                        phi_12611_ = _e5299_;
                                                        phi_12612_ = _e5301_;
                                                    }
                                                    let _e6206_ = phi_12605_;
                                                    let _e6208_ = phi_12606_;
                                                    let _e6210_ = phi_12607_;
                                                    let _e6212_ = phi_12608_;
                                                    let _e6214_ = phi_12609_;
                                                    let _e6216_ = phi_12610_;
                                                    let _e6218_ = phi_12611_;
                                                    let _e6220_ = phi_12612_;
                                                    phi_12613_ = _e6206_;
                                                    phi_12614_ = _e6208_;
                                                    phi_12615_ = _e6210_;
                                                    phi_12616_ = _e6212_;
                                                    phi_12617_ = _e6214_;
                                                    phi_12618_ = _e6216_;
                                                    phi_12619_ = _e6218_;
                                                    phi_12620_ = _e6220_;
                                                }
                                                let _e6232_ = phi_12613_;
                                                let _e6234_ = phi_12614_;
                                                let _e6236_ = phi_12615_;
                                                let _e6238_ = phi_12616_;
                                                let _e6240_ = phi_12617_;
                                                let _e6242_ = phi_12618_;
                                                let _e6244_ = phi_12619_;
                                                let _e6246_ = phi_12620_;
                                                phi_20027_ = _e5763_;
                                                phi_12621_ = _e6232_;
                                                phi_12622_ = _e6234_;
                                                phi_12623_ = _e6236_;
                                                phi_12624_ = _e6238_;
                                                phi_12625_ = _e6240_;
                                                phi_12626_ = _e6242_;
                                                phi_12627_ = _e6244_;
                                                phi_12628_ = _e6246_;
                                            }
                                            let _e6248_ = phi_20027_;
                                            let _e6250_ = phi_12621_;
                                            let _e6252_ = phi_12622_;
                                            let _e6254_ = phi_12623_;
                                            let _e6256_ = phi_12624_;
                                            let _e6258_ = phi_12625_;
                                            let _e6260_ = phi_12626_;
                                            let _e6262_ = phi_12627_;
                                            let _e6264_ = phi_12628_;
                                            phi_20026_ = _e6248_;
                                            phi_8670_ = _e6250_;
                                            phi_8673_ = _e5287_;
                                            phi_8675_ = _e6252_;
                                            phi_8677_ = _e5289_;
                                            phi_8679_ = _e6254_;
                                            phi_8681_ = _e5291_;
                                            phi_8683_ = _e6256_;
                                            phi_8685_ = _e6258_;
                                            phi_8687_ = _e6260_;
                                            phi_8689_ = _e6262_;
                                            phi_8691_ = _e6264_;
                                            phi_8693_ = (_e4180_ + 1u);
                                        } else {
                                            phi_20026_ = _e4156_;
                                            phi_8670_ = vec4<f32>();
                                            phi_8673_ = vec4<f32>();
                                            phi_8675_ = vec4<f32>();
                                            phi_8677_ = vec4<f32>();
                                            phi_8679_ = vec4<f32>();
                                            phi_8681_ = vec4<f32>();
                                            phi_8683_ = vec4<f32>();
                                            phi_8685_ = vec4<f32>();
                                            phi_8687_ = vec4<f32>();
                                            phi_8689_ = vec4<f32>();
                                            phi_8691_ = vec4<f32>();
                                            phi_8693_ = u32();
                                        }
                                        let _e6267_ = phi_20026_;
                                        let _e6269_ = phi_8670_;
                                        let _e6271_ = phi_8673_;
                                        let _e6273_ = phi_8675_;
                                        let _e6275_ = phi_8677_;
                                        let _e6277_ = phi_8679_;
                                        let _e6279_ = phi_8681_;
                                        let _e6281_ = phi_8683_;
                                        let _e6283_ = phi_8685_;
                                        let _e6285_ = phi_8687_;
                                        let _e6287_ = phi_8689_;
                                        let _e6289_ = phi_8691_;
                                        let _e6291_ = phi_8693_;
                                        phi_19681_ = _e6267_;
                                        phi_8669_ = _e6269_;
                                        phi_8672_ = _e6271_;
                                        phi_8674_ = _e6273_;
                                        phi_8676_ = _e6275_;
                                        phi_8678_ = _e6277_;
                                        phi_8680_ = _e6279_;
                                        phi_8682_ = _e6281_;
                                        phi_8684_ = _e6283_;
                                        phi_8686_ = _e6285_;
                                        phi_8688_ = _e6287_;
                                        phi_8690_ = _e6289_;
                                        phi_8692_ = _e6291_;
                                        phi_20025_ = _e6267_;
                                        if !(_e4181_) {
                                            break;
                                        }
                                    }
                                    let _e6294_ = phi_20025_;
                                    if _e6294_ {
                                        break;
                                    }
                                    if (_e137_ == 2u) {
                                        if _e291_ {
                                            let _e6296_ = (_e299_ * _e286_);
                                            if (_e285_ == 0u) {
                                                if _e134_ {
                                                    let _e6653_ = bitcast<u32>(_e727_.x);
                                                    let _e6654_ = (_e6653_ & 2139095040u);
                                                    if (_e6654_ == 2139095040u) {
                                                        phi_12656_ = true;
                                                    } else {
                                                        phi_12656_ = (_e6654_ == 0u);
                                                    }
                                                    let _e6658_ = phi_12656_;
                                                    let _e6662_ = bitcast<u32>(_e727_.y);
                                                    let _e6663_ = (_e6662_ & 2139095040u);
                                                    if (_e6663_ == 2139095040u) {
                                                        phi_12673_ = true;
                                                    } else {
                                                        phi_12673_ = (_e6663_ == 0u);
                                                    }
                                                    let _e6667_ = phi_12673_;
                                                    let _e6671_ = bitcast<u32>(_e727_.z);
                                                    let _e6672_ = (_e6671_ & 2139095040u);
                                                    if (_e6672_ == 2139095040u) {
                                                        phi_12690_ = true;
                                                    } else {
                                                        phi_12690_ = (_e6672_ == 0u);
                                                    }
                                                    let _e6676_ = phi_12690_;
                                                    let _e6680_ = local_58_;
                                                    let _e6685_ = local_59_;
                                                    let _e6691_ = local_60_;
                                                    let _e6697_ = local_61_;
                                                    let _e6702_ = bitcast<u32>(((((_e6680_.x * _e243_.x) + (_e6685_.y * _e243_.y)) + (_e6691_.z * _e243_.z)) + (_e6697_.w * _e243_.w)));
                                                    let _e6703_ = (_e6702_ & 2139095040u);
                                                    if (_e6703_ == 2139095040u) {
                                                        phi_12721_ = true;
                                                    } else {
                                                        phi_12721_ = (_e6703_ == 0u);
                                                    }
                                                    let _e6707_ = phi_12721_;
                                                    let _e6721_ = bitcast<u32>(((((_e6680_.x * _e257_.x) + (_e6685_.y * _e257_.y)) + (_e6691_.z * _e257_.z)) + (_e6697_.w * _e257_.w)));
                                                    let _e6722_ = (_e6721_ & 2139095040u);
                                                    if (_e6722_ == 2139095040u) {
                                                        phi_12752_ = true;
                                                    } else {
                                                        phi_12752_ = (_e6722_ == 0u);
                                                    }
                                                    let _e6726_ = phi_12752_;
                                                    let _e6740_ = bitcast<u32>(((((_e6680_.x * _e271_.x) + (_e6685_.y * _e271_.y)) + (_e6691_.z * _e271_.z)) + (_e6697_.w * _e271_.w)));
                                                    let _e6741_ = (_e6740_ & 2139095040u);
                                                    if (_e6741_ == 2139095040u) {
                                                        phi_12783_ = true;
                                                    } else {
                                                        phi_12783_ = (_e6741_ == 0u);
                                                    }
                                                    let _e6745_ = phi_12783_;
                                                    let _e6750_ = local_62_;
                                                    let _e6753_ = local_63_;
                                                    let _e6756_ = local_64_;
                                                    phi_13139_ = type_31_(vec4<f32>(bitcast<f32>(select(_e6702_, 0u, _e6707_)), bitcast<f32>(select(_e6721_, 0u, _e6726_)), bitcast<f32>(select(_e6740_, 0u, _e6745_)), 0f), vec4<f32>(0f, 0f, 0f, 0f), (_e6750_ * bitcast<f32>(select(_e6653_, 0u, _e6658_))), vec4<f32>(0f, 0f, 0f, 0f), (_e6753_ * bitcast<f32>(select(_e6662_, 0u, _e6667_))), vec4<f32>(0f, 0f, 0f, 0f), (_e6756_ * bitcast<f32>(select(_e6671_, 0u, _e6676_))), vec4<f32>(0f, 0f, 0f, 0f));
                                                } else {
                                                    let _e6396_ = bitcast<u32>(_e727_.x);
                                                    let _e6397_ = (_e6396_ & 2139095040u);
                                                    if (_e6397_ == 2139095040u) {
                                                        phi_12805_ = true;
                                                    } else {
                                                        phi_12805_ = (_e6397_ == 0u);
                                                    }
                                                    let _e6401_ = phi_12805_;
                                                    let _e6403_ = bitcast<f32>(select(_e6396_, 0u, _e6401_));
                                                    let _e6405_ = bitcast<u32>(_e727_.y);
                                                    let _e6406_ = (_e6405_ & 2139095040u);
                                                    if (_e6406_ == 2139095040u) {
                                                        phi_12822_ = true;
                                                    } else {
                                                        phi_12822_ = (_e6406_ == 0u);
                                                    }
                                                    let _e6410_ = phi_12822_;
                                                    let _e6412_ = bitcast<f32>(select(_e6405_, 0u, _e6410_));
                                                    let _e6414_ = bitcast<u32>(_e727_.z);
                                                    let _e6415_ = (_e6414_ & 2139095040u);
                                                    if (_e6415_ == 2139095040u) {
                                                        phi_12839_ = true;
                                                    } else {
                                                        phi_12839_ = (_e6415_ == 0u);
                                                    }
                                                    let _e6419_ = phi_12839_;
                                                    let _e6421_ = bitcast<f32>(select(_e6414_, 0u, _e6419_));
                                                    let _e6423_ = bitcast<u32>(_e727_.w);
                                                    let _e6424_ = (_e6423_ & 2139095040u);
                                                    if (_e6424_ == 2139095040u) {
                                                        phi_12856_ = true;
                                                    } else {
                                                        phi_12856_ = (_e6424_ == 0u);
                                                    }
                                                    let _e6428_ = phi_12856_;
                                                    let _e6430_ = bitcast<f32>(select(_e6423_, 0u, _e6428_));
                                                    let _e6432_ = bitcast<u32>(_e725_.x);
                                                    let _e6433_ = (_e6432_ & 2139095040u);
                                                    if (_e6433_ == 2139095040u) {
                                                        phi_12873_ = true;
                                                    } else {
                                                        phi_12873_ = (_e6433_ == 0u);
                                                    }
                                                    let _e6437_ = phi_12873_;
                                                    let _e6439_ = bitcast<f32>(select(_e6432_, 0u, _e6437_));
                                                    let _e6441_ = bitcast<u32>(_e725_.y);
                                                    let _e6442_ = (_e6441_ & 2139095040u);
                                                    if (_e6442_ == 2139095040u) {
                                                        phi_12890_ = true;
                                                    } else {
                                                        phi_12890_ = (_e6442_ == 0u);
                                                    }
                                                    let _e6446_ = phi_12890_;
                                                    let _e6448_ = bitcast<f32>(select(_e6441_, 0u, _e6446_));
                                                    let _e6450_ = (0.5f * (_e6403_ + _e6412_));
                                                    let _e6452_ = (0.5f * (_e6403_ - _e6412_));
                                                    let _e6454_ = (0.5f * (_e6421_ + _e6430_));
                                                    let _e6456_ = (0.5f * (_e6421_ - _e6430_));
                                                    let _e6458_ = (0.5f * (_e6439_ + _e6448_));
                                                    let _e6460_ = (0.5f * (_e6439_ - _e6448_));
                                                    let _e6462_ = local_50_;
                                                    let _e6465_ = local_51_;
                                                    let _e6467_ = (_e6462_.x + _e6465_.x);
                                                    let _e6469_ = local_52_;
                                                    let _e6472_ = local_53_;
                                                    let _e6474_ = (_e6469_.y + _e6472_.y);
                                                    let _e6476_ = local_54_;
                                                    let _e6479_ = local_55_;
                                                    let _e6481_ = (_e6476_.z + _e6479_.z);
                                                    let _e6483_ = local_56_;
                                                    let _e6486_ = local_57_;
                                                    let _e6488_ = (_e6483_.w + _e6486_.w);
                                                    let _e6489_ = (_e6462_.x - _e6465_.x);
                                                    let _e6490_ = (_e6469_.y - _e6472_.y);
                                                    let _e6491_ = (_e6476_.z - _e6479_.z);
                                                    let _e6492_ = (_e6483_.w - _e6486_.w);
                                                    let _e6503_ = ((((_e6467_ * _e243_.x) + (_e6474_ * _e243_.y)) + (_e6481_ * _e243_.z)) + (_e6488_ * _e243_.w));
                                                    let _e6514_ = ((((_e6489_ * _e250_.x) + (_e6490_ * _e250_.y)) + (_e6491_ * _e250_.z)) + (_e6492_ * _e250_.w));
                                                    let _e6525_ = ((((_e6467_ * _e257_.x) + (_e6474_ * _e257_.y)) + (_e6481_ * _e257_.z)) + (_e6488_ * _e257_.w));
                                                    let _e6536_ = ((((_e6489_ * _e264_.x) + (_e6490_ * _e264_.y)) + (_e6491_ * _e264_.z)) + (_e6492_ * _e264_.w));
                                                    let _e6547_ = ((((_e6467_ * _e271_.x) + (_e6474_ * _e271_.y)) + (_e6481_ * _e271_.z)) + (_e6488_ * _e271_.w));
                                                    let _e6558_ = ((((_e6489_ * _e278_.x) + (_e6490_ * _e278_.y)) + (_e6491_ * _e278_.z)) + (_e6492_ * _e278_.w));
                                                    let _e6561_ = bitcast<u32>((0.5f * (_e6503_ + _e6514_)));
                                                    let _e6562_ = (_e6561_ & 2139095040u);
                                                    if (_e6562_ == 2139095040u) {
                                                        phi_13010_ = true;
                                                    } else {
                                                        phi_13010_ = (_e6562_ == 0u);
                                                    }
                                                    let _e6566_ = phi_13010_;
                                                    let _e6571_ = bitcast<u32>((0.5f * (_e6503_ - _e6514_)));
                                                    let _e6572_ = (_e6571_ & 2139095040u);
                                                    if (_e6572_ == 2139095040u) {
                                                        phi_13028_ = true;
                                                    } else {
                                                        phi_13028_ = (_e6572_ == 0u);
                                                    }
                                                    let _e6576_ = phi_13028_;
                                                    let _e6581_ = bitcast<u32>((0.5f * (_e6525_ + _e6536_)));
                                                    let _e6582_ = (_e6581_ & 2139095040u);
                                                    if (_e6582_ == 2139095040u) {
                                                        phi_13046_ = true;
                                                    } else {
                                                        phi_13046_ = (_e6582_ == 0u);
                                                    }
                                                    let _e6586_ = phi_13046_;
                                                    let _e6591_ = bitcast<u32>((0.5f * (_e6525_ - _e6536_)));
                                                    let _e6592_ = (_e6591_ & 2139095040u);
                                                    if (_e6592_ == 2139095040u) {
                                                        phi_13064_ = true;
                                                    } else {
                                                        phi_13064_ = (_e6592_ == 0u);
                                                    }
                                                    let _e6596_ = phi_13064_;
                                                    let _e6602_ = bitcast<u32>((0.5f * (_e6547_ + _e6558_)));
                                                    let _e6603_ = (_e6602_ & 2139095040u);
                                                    if (_e6603_ == 2139095040u) {
                                                        phi_13083_ = true;
                                                    } else {
                                                        phi_13083_ = (_e6603_ == 0u);
                                                    }
                                                    let _e6607_ = phi_13083_;
                                                    let _e6612_ = bitcast<u32>((0.5f * (_e6547_ - _e6558_)));
                                                    let _e6613_ = (_e6612_ & 2139095040u);
                                                    if (_e6613_ == 2139095040u) {
                                                        phi_13101_ = true;
                                                    } else {
                                                        phi_13101_ = (_e6613_ == 0u);
                                                    }
                                                    let _e6617_ = phi_13101_;
                                                    phi_13139_ = type_31_(vec4<f32>(bitcast<f32>(select(_e6561_, 0u, _e6566_)), bitcast<f32>(select(_e6571_, 0u, _e6576_)), bitcast<f32>(select(_e6581_, 0u, _e6586_)), bitcast<f32>(select(_e6591_, 0u, _e6596_))), vec4<f32>(bitcast<f32>(select(_e6602_, 0u, _e6607_)), bitcast<f32>(select(_e6612_, 0u, _e6617_)), 0f, 0f), vec4<f32>((_e6467_ * _e6450_), (_e6474_ * _e6450_), (_e6481_ * _e6450_), (_e6488_ * _e6450_)), vec4<f32>((_e6489_ * _e6452_), (_e6490_ * _e6452_), (_e6491_ * _e6452_), (_e6492_ * _e6452_)), vec4<f32>((_e6467_ * _e6454_), (_e6474_ * _e6454_), (_e6481_ * _e6454_), (_e6488_ * _e6454_)), vec4<f32>((_e6489_ * _e6456_), (_e6490_ * _e6456_), (_e6491_ * _e6456_), (_e6492_ * _e6456_)), vec4<f32>((_e6467_ * _e6458_), (_e6474_ * _e6458_), (_e6481_ * _e6458_), (_e6488_ * _e6458_)), vec4<f32>((_e6489_ * _e6460_), (_e6490_ * _e6460_), (_e6491_ * _e6460_), (_e6492_ * _e6460_)));
                                                }
                                                let _e6760_ = phi_13139_;
                                                let _e6768_ = (_e6296_ < _e102_);
                                                if _e6768_ {
                                                    if _e6768_ {
                                                    } else {
                                                        break;
                                                    }
                                                    downstream_adjs.member[_e6296_] = _e6760_.member;
                                                }
                                                if _e134_ {
                                                } else {
                                                    let _e6771_ = (_e6296_ + 1u);
                                                    let _e6773_ = (_e6771_ < _e102_);
                                                    if _e6773_ {
                                                        if _e6773_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6771_] = _e6760_.member_1_;
                                                    }
                                                }
                                                phi_13334_ = _e6760_.member_7_;
                                                phi_13335_ = _e6760_.member_6_;
                                                phi_13336_ = _e6760_.member_5_;
                                                phi_13337_ = _e6760_.member_4_;
                                                phi_13338_ = _e6760_.member_3_;
                                                phi_13339_ = _e6760_.member_2_;
                                            } else {
                                                let _e6299_ = local_42_;
                                                let _e6301_ = bitcast<u32>(_e6299_.x);
                                                let _e6302_ = (_e6301_ & 2139095040u);
                                                if (_e6302_ == 2139095040u) {
                                                    phi_13183_ = true;
                                                } else {
                                                    phi_13183_ = (_e6302_ == 0u);
                                                }
                                                let _e6306_ = phi_13183_;
                                                let _e6310_ = local_43_;
                                                let _e6312_ = bitcast<u32>(_e6310_.y);
                                                let _e6313_ = (_e6312_ & 2139095040u);
                                                if (_e6313_ == 2139095040u) {
                                                    phi_13200_ = true;
                                                } else {
                                                    phi_13200_ = (_e6313_ == 0u);
                                                }
                                                let _e6317_ = phi_13200_;
                                                let _e6321_ = local_44_;
                                                let _e6323_ = bitcast<u32>(_e6321_.z);
                                                let _e6324_ = (_e6323_ & 2139095040u);
                                                if (_e6324_ == 2139095040u) {
                                                    phi_13217_ = true;
                                                } else {
                                                    phi_13217_ = (_e6324_ == 0u);
                                                }
                                                let _e6328_ = phi_13217_;
                                                let _e6332_ = local_45_;
                                                let _e6334_ = bitcast<u32>(_e6332_.w);
                                                let _e6335_ = (_e6334_ & 2139095040u);
                                                if (_e6335_ == 2139095040u) {
                                                    phi_13234_ = true;
                                                } else {
                                                    phi_13234_ = (_e6335_ == 0u);
                                                }
                                                let _e6339_ = phi_13234_;
                                                let _e6343_ = (_e6296_ < _e102_);
                                                if _e6343_ {
                                                    if _e6343_ {
                                                    } else {
                                                        break;
                                                    }
                                                    downstream_adjs.member[_e6296_] = vec4<f32>(bitcast<f32>(select(_e6301_, 0u, _e6306_)), bitcast<f32>(select(_e6312_, 0u, _e6317_)), bitcast<f32>(select(_e6323_, 0u, _e6328_)), bitcast<f32>(select(_e6334_, 0u, _e6339_)));
                                                }
                                                if _e134_ {
                                                } else {
                                                    let _e6346_ = (_e6296_ + 1u);
                                                    let _e6348_ = local_46_;
                                                    let _e6350_ = bitcast<u32>(_e6348_.x);
                                                    let _e6351_ = (_e6350_ & 2139095040u);
                                                    if (_e6351_ == 2139095040u) {
                                                        phi_13266_ = true;
                                                    } else {
                                                        phi_13266_ = (_e6351_ == 0u);
                                                    }
                                                    let _e6355_ = phi_13266_;
                                                    let _e6359_ = local_47_;
                                                    let _e6361_ = bitcast<u32>(_e6359_.y);
                                                    let _e6362_ = (_e6361_ & 2139095040u);
                                                    if (_e6362_ == 2139095040u) {
                                                        phi_13283_ = true;
                                                    } else {
                                                        phi_13283_ = (_e6362_ == 0u);
                                                    }
                                                    let _e6366_ = phi_13283_;
                                                    let _e6370_ = local_48_;
                                                    let _e6372_ = bitcast<u32>(_e6370_.z);
                                                    let _e6373_ = (_e6372_ & 2139095040u);
                                                    if (_e6373_ == 2139095040u) {
                                                        phi_13300_ = true;
                                                    } else {
                                                        phi_13300_ = (_e6373_ == 0u);
                                                    }
                                                    let _e6377_ = phi_13300_;
                                                    let _e6381_ = local_49_;
                                                    let _e6383_ = bitcast<u32>(_e6381_.w);
                                                    let _e6384_ = (_e6383_ & 2139095040u);
                                                    if (_e6384_ == 2139095040u) {
                                                        phi_13317_ = true;
                                                    } else {
                                                        phi_13317_ = (_e6384_ == 0u);
                                                    }
                                                    let _e6388_ = phi_13317_;
                                                    let _e6392_ = (_e6346_ < _e102_);
                                                    if _e6392_ {
                                                        if _e6392_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6346_] = vec4<f32>(bitcast<f32>(select(_e6350_, 0u, _e6355_)), bitcast<f32>(select(_e6361_, 0u, _e6366_)), bitcast<f32>(select(_e6372_, 0u, _e6377_)), bitcast<f32>(select(_e6383_, 0u, _e6388_)));
                                                    }
                                                }
                                                phi_13334_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_13335_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_13336_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_13337_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_13338_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_13339_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e6777_ = phi_13334_;
                                            let _e6779_ = phi_13335_;
                                            let _e6781_ = phi_13336_;
                                            let _e6783_ = phi_13337_;
                                            let _e6785_ = phi_13338_;
                                            let _e6787_ = phi_13339_;
                                            if _e282_ {
                                                let _e6790_ = ((_e300_ * _e286_) + (_e299_ * _e287_));
                                                if _e134_ {
                                                    let _e6987_ = local_81_;
                                                    let _e6989_ = bitcast<u32>(_e6987_.x);
                                                    let _e6990_ = (_e6989_ & 2139095040u);
                                                    if (_e6990_ == 2139095040u) {
                                                        phi_13360_ = true;
                                                    } else {
                                                        phi_13360_ = (_e6990_ == 0u);
                                                    }
                                                    let _e6994_ = phi_13360_;
                                                    let _e6998_ = local_82_;
                                                    let _e7000_ = bitcast<u32>(_e6998_.y);
                                                    let _e7001_ = (_e7000_ & 2139095040u);
                                                    if (_e7001_ == 2139095040u) {
                                                        phi_13377_ = true;
                                                    } else {
                                                        phi_13377_ = (_e7001_ == 0u);
                                                    }
                                                    let _e7005_ = phi_13377_;
                                                    let _e7009_ = local_83_;
                                                    let _e7011_ = bitcast<u32>(_e7009_.z);
                                                    let _e7012_ = (_e7011_ & 2139095040u);
                                                    if (_e7012_ == 2139095040u) {
                                                        phi_13394_ = true;
                                                    } else {
                                                        phi_13394_ = (_e7012_ == 0u);
                                                    }
                                                    let _e7016_ = phi_13394_;
                                                    let _e7020_ = local_84_;
                                                    let _e7022_ = bitcast<u32>(_e7020_.w);
                                                    let _e7023_ = (_e7022_ & 2139095040u);
                                                    if (_e7023_ == 2139095040u) {
                                                        phi_13411_ = true;
                                                    } else {
                                                        phi_13411_ = (_e7023_ == 0u);
                                                    }
                                                    let _e7027_ = phi_13411_;
                                                    let _e7031_ = (_e6790_ < _e102_);
                                                    if _e7031_ {
                                                        if _e7031_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6790_] = vec4<f32>(bitcast<f32>(select(_e6989_, 0u, _e6994_)), bitcast<f32>(select(_e7000_, 0u, _e7005_)), bitcast<f32>(select(_e7011_, 0u, _e7016_)), bitcast<f32>(select(_e7022_, 0u, _e7027_)));
                                                    }
                                                    let _e7034_ = (_e6790_ + 1u);
                                                    let _e7036_ = local_85_;
                                                    let _e7038_ = bitcast<u32>(_e7036_.x);
                                                    let _e7039_ = (_e7038_ & 2139095040u);
                                                    if (_e7039_ == 2139095040u) {
                                                        phi_13440_ = true;
                                                    } else {
                                                        phi_13440_ = (_e7039_ == 0u);
                                                    }
                                                    let _e7043_ = phi_13440_;
                                                    let _e7047_ = local_86_;
                                                    let _e7049_ = bitcast<u32>(_e7047_.y);
                                                    let _e7050_ = (_e7049_ & 2139095040u);
                                                    if (_e7050_ == 2139095040u) {
                                                        phi_13457_ = true;
                                                    } else {
                                                        phi_13457_ = (_e7050_ == 0u);
                                                    }
                                                    let _e7054_ = phi_13457_;
                                                    let _e7058_ = local_87_;
                                                    let _e7060_ = bitcast<u32>(_e7058_.z);
                                                    let _e7061_ = (_e7060_ & 2139095040u);
                                                    if (_e7061_ == 2139095040u) {
                                                        phi_13474_ = true;
                                                    } else {
                                                        phi_13474_ = (_e7061_ == 0u);
                                                    }
                                                    let _e7065_ = phi_13474_;
                                                    let _e7069_ = local_88_;
                                                    let _e7071_ = bitcast<u32>(_e7069_.w);
                                                    let _e7072_ = (_e7071_ & 2139095040u);
                                                    if (_e7072_ == 2139095040u) {
                                                        phi_13491_ = true;
                                                    } else {
                                                        phi_13491_ = (_e7072_ == 0u);
                                                    }
                                                    let _e7076_ = phi_13491_;
                                                    let _e7080_ = (_e7034_ < _e102_);
                                                    if _e7080_ {
                                                        if _e7080_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e7034_] = vec4<f32>(bitcast<f32>(select(_e7038_, 0u, _e7043_)), bitcast<f32>(select(_e7049_, 0u, _e7054_)), bitcast<f32>(select(_e7060_, 0u, _e7065_)), bitcast<f32>(select(_e7071_, 0u, _e7076_)));
                                                    }
                                                } else {
                                                    let _e6792_ = local_65_;
                                                    let _e6794_ = bitcast<u32>(_e6792_.x);
                                                    let _e6795_ = (_e6794_ & 2139095040u);
                                                    if (_e6795_ == 2139095040u) {
                                                        phi_13519_ = true;
                                                    } else {
                                                        phi_13519_ = (_e6795_ == 0u);
                                                    }
                                                    let _e6799_ = phi_13519_;
                                                    let _e6803_ = local_66_;
                                                    let _e6805_ = bitcast<u32>(_e6803_.y);
                                                    let _e6806_ = (_e6805_ & 2139095040u);
                                                    if (_e6806_ == 2139095040u) {
                                                        phi_13536_ = true;
                                                    } else {
                                                        phi_13536_ = (_e6806_ == 0u);
                                                    }
                                                    let _e6810_ = phi_13536_;
                                                    let _e6814_ = local_67_;
                                                    let _e6816_ = bitcast<u32>(_e6814_.z);
                                                    let _e6817_ = (_e6816_ & 2139095040u);
                                                    if (_e6817_ == 2139095040u) {
                                                        phi_13553_ = true;
                                                    } else {
                                                        phi_13553_ = (_e6817_ == 0u);
                                                    }
                                                    let _e6821_ = phi_13553_;
                                                    let _e6825_ = local_68_;
                                                    let _e6827_ = bitcast<u32>(_e6825_.w);
                                                    let _e6828_ = (_e6827_ & 2139095040u);
                                                    if (_e6828_ == 2139095040u) {
                                                        phi_13570_ = true;
                                                    } else {
                                                        phi_13570_ = (_e6828_ == 0u);
                                                    }
                                                    let _e6832_ = phi_13570_;
                                                    let _e6836_ = (_e6790_ < _e102_);
                                                    if _e6836_ {
                                                        if _e6836_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6790_] = vec4<f32>(bitcast<f32>(select(_e6794_, 0u, _e6799_)), bitcast<f32>(select(_e6805_, 0u, _e6810_)), bitcast<f32>(select(_e6816_, 0u, _e6821_)), bitcast<f32>(select(_e6827_, 0u, _e6832_)));
                                                    }
                                                    let _e6839_ = (_e6790_ + 1u);
                                                    let _e6841_ = local_69_;
                                                    let _e6843_ = bitcast<u32>(_e6841_.x);
                                                    let _e6844_ = (_e6843_ & 2139095040u);
                                                    if (_e6844_ == 2139095040u) {
                                                        phi_13599_ = true;
                                                    } else {
                                                        phi_13599_ = (_e6844_ == 0u);
                                                    }
                                                    let _e6848_ = phi_13599_;
                                                    let _e6852_ = local_70_;
                                                    let _e6854_ = bitcast<u32>(_e6852_.y);
                                                    let _e6855_ = (_e6854_ & 2139095040u);
                                                    if (_e6855_ == 2139095040u) {
                                                        phi_13616_ = true;
                                                    } else {
                                                        phi_13616_ = (_e6855_ == 0u);
                                                    }
                                                    let _e6859_ = phi_13616_;
                                                    let _e6863_ = local_71_;
                                                    let _e6865_ = bitcast<u32>(_e6863_.z);
                                                    let _e6866_ = (_e6865_ & 2139095040u);
                                                    if (_e6866_ == 2139095040u) {
                                                        phi_13633_ = true;
                                                    } else {
                                                        phi_13633_ = (_e6866_ == 0u);
                                                    }
                                                    let _e6870_ = phi_13633_;
                                                    let _e6874_ = local_72_;
                                                    let _e6876_ = bitcast<u32>(_e6874_.w);
                                                    let _e6877_ = (_e6876_ & 2139095040u);
                                                    if (_e6877_ == 2139095040u) {
                                                        phi_13650_ = true;
                                                    } else {
                                                        phi_13650_ = (_e6877_ == 0u);
                                                    }
                                                    let _e6881_ = phi_13650_;
                                                    let _e6885_ = (_e6839_ < _e102_);
                                                    if _e6885_ {
                                                        if _e6885_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6839_] = vec4<f32>(bitcast<f32>(select(_e6843_, 0u, _e6848_)), bitcast<f32>(select(_e6854_, 0u, _e6859_)), bitcast<f32>(select(_e6865_, 0u, _e6870_)), bitcast<f32>(select(_e6876_, 0u, _e6881_)));
                                                    }
                                                    let _e6888_ = (_e6790_ + 2u);
                                                    let _e6890_ = local_73_;
                                                    let _e6892_ = bitcast<u32>(_e6890_.x);
                                                    let _e6893_ = (_e6892_ & 2139095040u);
                                                    if (_e6893_ == 2139095040u) {
                                                        phi_13679_ = true;
                                                    } else {
                                                        phi_13679_ = (_e6893_ == 0u);
                                                    }
                                                    let _e6897_ = phi_13679_;
                                                    let _e6901_ = local_74_;
                                                    let _e6903_ = bitcast<u32>(_e6901_.y);
                                                    let _e6904_ = (_e6903_ & 2139095040u);
                                                    if (_e6904_ == 2139095040u) {
                                                        phi_13696_ = true;
                                                    } else {
                                                        phi_13696_ = (_e6904_ == 0u);
                                                    }
                                                    let _e6908_ = phi_13696_;
                                                    let _e6912_ = local_75_;
                                                    let _e6914_ = bitcast<u32>(_e6912_.z);
                                                    let _e6915_ = (_e6914_ & 2139095040u);
                                                    if (_e6915_ == 2139095040u) {
                                                        phi_13713_ = true;
                                                    } else {
                                                        phi_13713_ = (_e6915_ == 0u);
                                                    }
                                                    let _e6919_ = phi_13713_;
                                                    let _e6923_ = local_76_;
                                                    let _e6925_ = bitcast<u32>(_e6923_.w);
                                                    let _e6926_ = (_e6925_ & 2139095040u);
                                                    if (_e6926_ == 2139095040u) {
                                                        phi_13730_ = true;
                                                    } else {
                                                        phi_13730_ = (_e6926_ == 0u);
                                                    }
                                                    let _e6930_ = phi_13730_;
                                                    let _e6934_ = (_e6888_ < _e102_);
                                                    if _e6934_ {
                                                        if _e6934_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6888_] = vec4<f32>(bitcast<f32>(select(_e6892_, 0u, _e6897_)), bitcast<f32>(select(_e6903_, 0u, _e6908_)), bitcast<f32>(select(_e6914_, 0u, _e6919_)), bitcast<f32>(select(_e6925_, 0u, _e6930_)));
                                                    }
                                                    let _e6937_ = (_e6790_ + 3u);
                                                    let _e6939_ = local_77_;
                                                    let _e6941_ = bitcast<u32>(_e6939_.x);
                                                    let _e6942_ = (_e6941_ & 2139095040u);
                                                    if (_e6942_ == 2139095040u) {
                                                        phi_13759_ = true;
                                                    } else {
                                                        phi_13759_ = (_e6942_ == 0u);
                                                    }
                                                    let _e6946_ = phi_13759_;
                                                    let _e6950_ = local_78_;
                                                    let _e6952_ = bitcast<u32>(_e6950_.y);
                                                    let _e6953_ = (_e6952_ & 2139095040u);
                                                    if (_e6953_ == 2139095040u) {
                                                        phi_13776_ = true;
                                                    } else {
                                                        phi_13776_ = (_e6953_ == 0u);
                                                    }
                                                    let _e6957_ = phi_13776_;
                                                    let _e6961_ = local_79_;
                                                    let _e6963_ = bitcast<u32>(_e6961_.z);
                                                    let _e6964_ = (_e6963_ & 2139095040u);
                                                    if (_e6964_ == 2139095040u) {
                                                        phi_13793_ = true;
                                                    } else {
                                                        phi_13793_ = (_e6964_ == 0u);
                                                    }
                                                    let _e6968_ = phi_13793_;
                                                    let _e6972_ = local_80_;
                                                    let _e6974_ = bitcast<u32>(_e6972_.w);
                                                    let _e6975_ = (_e6974_ & 2139095040u);
                                                    if (_e6975_ == 2139095040u) {
                                                        phi_13810_ = true;
                                                    } else {
                                                        phi_13810_ = (_e6975_ == 0u);
                                                    }
                                                    let _e6979_ = phi_13810_;
                                                    let _e6983_ = (_e6937_ < _e102_);
                                                    if _e6983_ {
                                                        if _e6983_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6937_] = vec4<f32>(bitcast<f32>(select(_e6941_, 0u, _e6946_)), bitcast<f32>(select(_e6952_, 0u, _e6957_)), bitcast<f32>(select(_e6963_, 0u, _e6968_)), bitcast<f32>(select(_e6974_, 0u, _e6979_)));
                                                    }
                                                }
                                            }
                                            phi_13827_ = _e6777_;
                                            phi_13828_ = _e6779_;
                                            phi_13829_ = _e6781_;
                                            phi_13830_ = _e6783_;
                                            phi_13831_ = _e6785_;
                                            phi_13832_ = _e6787_;
                                        } else {
                                            phi_13827_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13828_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13829_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13830_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13831_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13832_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e7084_ = phi_13827_;
                                        let _e7086_ = phi_13828_;
                                        let _e7088_ = phi_13829_;
                                        let _e7090_ = phi_13830_;
                                        let _e7092_ = phi_13831_;
                                        let _e7094_ = phi_13832_;
                                        let _e7097_ = (((_e128_ * _e122_) + _e143_) * 20u);
                                        let _e7099_ = local_89_;
                                        let _e7102_ = local_90_;
                                        let _e7105_ = local_91_;
                                        let _e7108_ = local_92_;
                                        let _e7110_ = (_e108_ & 255u);
                                        let _e7111_ = bitcast<u32>(_e7099_.x);
                                        let _e7112_ = (_e7111_ & 2139095040u);
                                        if (_e7112_ == 2139095040u) {
                                            phi_13852_ = true;
                                        } else {
                                            phi_13852_ = (_e7112_ == 0u);
                                        }
                                        let _e7116_ = phi_13852_;
                                        let _e7119_ = bitcast<u32>(_e7102_.y);
                                        let _e7120_ = (_e7119_ & 2139095040u);
                                        if (_e7120_ == 2139095040u) {
                                            phi_13868_ = true;
                                        } else {
                                            phi_13868_ = (_e7120_ == 0u);
                                        }
                                        let _e7124_ = phi_13868_;
                                        let _e7127_ = bitcast<u32>(_e7105_.z);
                                        let _e7128_ = (_e7127_ & 2139095040u);
                                        if (_e7128_ == 2139095040u) {
                                            phi_13884_ = true;
                                        } else {
                                            phi_13884_ = (_e7128_ == 0u);
                                        }
                                        let _e7132_ = phi_13884_;
                                        let _e7135_ = bitcast<u32>(_e7108_.w);
                                        let _e7136_ = (_e7135_ & 2139095040u);
                                        if (_e7136_ == 2139095040u) {
                                            phi_13900_ = true;
                                        } else {
                                            phi_13900_ = (_e7136_ == 0u);
                                        }
                                        let _e7140_ = phi_13900_;
                                        let _e7143_ = (_e7110_ < 1024u);
                                        if _e7143_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7110_] = bitcast<f32>(select(_e7111_, 0u, _e7116_));
                                        let _e7145_ = (256u + _e7110_);
                                        let _e7146_ = (_e7145_ < 1024u);
                                        if _e7146_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7145_] = bitcast<f32>(select(_e7119_, 0u, _e7124_));
                                        let _e7148_ = (512u + _e7110_);
                                        let _e7149_ = (_e7148_ < 1024u);
                                        if _e7149_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7148_] = bitcast<f32>(select(_e7127_, 0u, _e7132_));
                                        let _e7151_ = (768u + _e7110_);
                                        let _e7152_ = (_e7151_ < 1024u);
                                        if _e7152_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7151_] = bitcast<f32>(select(_e7135_, 0u, _e7140_));
                                        workgroupBarrier();
                                        phi_13934_ = 128u;
                                        loop {
                                            let _e7155_ = phi_13934_;
                                            let _e7156_ = (_e7155_ > 0u);
                                            if _e7156_ {
                                                if (_e7110_ < _e7155_) {
                                                    let _e7158_ = (_e7110_ + _e7155_);
                                                    if (_e7158_ < 1024u) {
                                                    } else {
                                                        phi_20054_ = true;
                                                        break;
                                                    }
                                                    let _e7161_ = scan_scratch[_e7158_];
                                                    if _e7143_ {
                                                    } else {
                                                        phi_20054_ = true;
                                                        break;
                                                    }
                                                    let _e7162_ = scan_scratch[_e7110_];
                                                    scan_scratch[_e7110_] = (_e7162_ + _e7161_);
                                                    let _e7164_ = (256u + _e7158_);
                                                    if (_e7164_ < 1024u) {
                                                    } else {
                                                        phi_20054_ = true;
                                                        break;
                                                    }
                                                    let _e7167_ = scan_scratch[_e7164_];
                                                    if _e7146_ {
                                                    } else {
                                                        phi_20054_ = true;
                                                        break;
                                                    }
                                                    let _e7168_ = scan_scratch[_e7145_];
                                                    scan_scratch[_e7145_] = (_e7168_ + _e7167_);
                                                    let _e7170_ = (512u + _e7158_);
                                                    if (_e7170_ < 1024u) {
                                                    } else {
                                                        phi_20054_ = true;
                                                        break;
                                                    }
                                                    let _e7173_ = scan_scratch[_e7170_];
                                                    if _e7149_ {
                                                    } else {
                                                        phi_20054_ = true;
                                                        break;
                                                    }
                                                    let _e7174_ = scan_scratch[_e7148_];
                                                    scan_scratch[_e7148_] = (_e7174_ + _e7173_);
                                                    let _e7176_ = (768u + _e7158_);
                                                    if (_e7176_ < 1024u) {
                                                    } else {
                                                        phi_20054_ = true;
                                                        break;
                                                    }
                                                    let _e7179_ = scan_scratch[_e7176_];
                                                    if _e7152_ {
                                                    } else {
                                                        phi_20054_ = true;
                                                        break;
                                                    }
                                                    let _e7180_ = scan_scratch[_e7151_];
                                                    scan_scratch[_e7151_] = (_e7180_ + _e7179_);
                                                }
                                                workgroupBarrier();
                                                phi_13935_ = (_e7155_ >> bitcast<u32>(1i));
                                            } else {
                                                phi_13935_ = u32();
                                            }
                                            let _e7185_ = phi_13935_;
                                            phi_13934_ = _e7185_;
                                            phi_20054_ = _e6294_;
                                            if !(_e7156_) {
                                                break;
                                            }
                                        }
                                        let _e7188_ = phi_20054_;
                                        if _e7188_ {
                                            break;
                                        }
                                        let _e7190_ = scan_scratch[0];
                                        let _e7191_ = bitcast<u32>(_e7190_);
                                        let _e7192_ = (_e7191_ & 2139095040u);
                                        if (_e7192_ == 2139095040u) {
                                            phi_14035_ = true;
                                        } else {
                                            phi_14035_ = (_e7192_ == 0u);
                                        }
                                        let _e7196_ = phi_14035_;
                                        let _e7200_ = scan_scratch[256];
                                        let _e7201_ = bitcast<u32>(_e7200_);
                                        let _e7202_ = (_e7201_ & 2139095040u);
                                        if (_e7202_ == 2139095040u) {
                                            phi_14053_ = true;
                                        } else {
                                            phi_14053_ = (_e7202_ == 0u);
                                        }
                                        let _e7206_ = phi_14053_;
                                        let _e7210_ = scan_scratch[512];
                                        let _e7211_ = bitcast<u32>(_e7210_);
                                        let _e7212_ = (_e7211_ & 2139095040u);
                                        if (_e7212_ == 2139095040u) {
                                            phi_14071_ = true;
                                        } else {
                                            phi_14071_ = (_e7212_ == 0u);
                                        }
                                        let _e7216_ = phi_14071_;
                                        let _e7220_ = scan_scratch[768];
                                        let _e7221_ = bitcast<u32>(_e7220_);
                                        let _e7222_ = (_e7221_ & 2139095040u);
                                        if (_e7222_ == 2139095040u) {
                                            phi_14089_ = true;
                                        } else {
                                            phi_14089_ = (_e7222_ == 0u);
                                        }
                                        let _e7226_ = phi_14089_;
                                        workgroupBarrier();
                                        let _e7229_ = (_e108_ == 0u);
                                        if _e7229_ {
                                            let _e7231_ = (_e7097_ < _e104_);
                                            if _e7231_ {
                                                if _e7231_ {
                                                } else {
                                                    break;
                                                }
                                                param_grads.member[_e7097_] = vec4<f32>(bitcast<f32>(select(_e7191_, 0u, _e7196_)), bitcast<f32>(select(_e7201_, 0u, _e7206_)), bitcast<f32>(select(_e7211_, 0u, _e7216_)), bitcast<f32>(select(_e7221_, 0u, _e7226_)));
                                            }
                                        }
                                        let _e7234_ = (_e7097_ + 1u);
                                        let _e7236_ = local_93_;
                                        let _e7239_ = local_94_;
                                        let _e7242_ = local_95_;
                                        let _e7245_ = local_96_;
                                        let _e7247_ = bitcast<u32>(_e7236_.x);
                                        let _e7248_ = (_e7247_ & 2139095040u);
                                        if (_e7248_ == 2139095040u) {
                                            phi_14126_ = true;
                                        } else {
                                            phi_14126_ = (_e7248_ == 0u);
                                        }
                                        let _e7252_ = phi_14126_;
                                        let _e7255_ = bitcast<u32>(_e7239_.y);
                                        let _e7256_ = (_e7255_ & 2139095040u);
                                        if (_e7256_ == 2139095040u) {
                                            phi_14142_ = true;
                                        } else {
                                            phi_14142_ = (_e7256_ == 0u);
                                        }
                                        let _e7260_ = phi_14142_;
                                        let _e7263_ = bitcast<u32>(_e7242_.z);
                                        let _e7264_ = (_e7263_ & 2139095040u);
                                        if (_e7264_ == 2139095040u) {
                                            phi_14158_ = true;
                                        } else {
                                            phi_14158_ = (_e7264_ == 0u);
                                        }
                                        let _e7268_ = phi_14158_;
                                        let _e7271_ = bitcast<u32>(_e7245_.w);
                                        let _e7272_ = (_e7271_ & 2139095040u);
                                        if (_e7272_ == 2139095040u) {
                                            phi_14174_ = true;
                                        } else {
                                            phi_14174_ = (_e7272_ == 0u);
                                        }
                                        let _e7276_ = phi_14174_;
                                        if _e7143_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7110_] = bitcast<f32>(select(_e7247_, 0u, _e7252_));
                                        if _e7146_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7145_] = bitcast<f32>(select(_e7255_, 0u, _e7260_));
                                        if _e7149_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7148_] = bitcast<f32>(select(_e7263_, 0u, _e7268_));
                                        if _e7152_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7151_] = bitcast<f32>(select(_e7271_, 0u, _e7276_));
                                        workgroupBarrier();
                                        phi_14208_ = 128u;
                                        loop {
                                            let _e7280_ = phi_14208_;
                                            let _e7281_ = (_e7280_ > 0u);
                                            if _e7281_ {
                                                if (_e7110_ < _e7280_) {
                                                    let _e7283_ = (_e7110_ + _e7280_);
                                                    if (_e7283_ < 1024u) {
                                                    } else {
                                                        phi_20183_ = true;
                                                        break;
                                                    }
                                                    let _e7286_ = scan_scratch[_e7283_];
                                                    if _e7143_ {
                                                    } else {
                                                        phi_20183_ = true;
                                                        break;
                                                    }
                                                    let _e7287_ = scan_scratch[_e7110_];
                                                    scan_scratch[_e7110_] = (_e7287_ + _e7286_);
                                                    let _e7289_ = (256u + _e7283_);
                                                    if (_e7289_ < 1024u) {
                                                    } else {
                                                        phi_20183_ = true;
                                                        break;
                                                    }
                                                    let _e7292_ = scan_scratch[_e7289_];
                                                    if _e7146_ {
                                                    } else {
                                                        phi_20183_ = true;
                                                        break;
                                                    }
                                                    let _e7293_ = scan_scratch[_e7145_];
                                                    scan_scratch[_e7145_] = (_e7293_ + _e7292_);
                                                    let _e7295_ = (512u + _e7283_);
                                                    if (_e7295_ < 1024u) {
                                                    } else {
                                                        phi_20183_ = true;
                                                        break;
                                                    }
                                                    let _e7298_ = scan_scratch[_e7295_];
                                                    if _e7149_ {
                                                    } else {
                                                        phi_20183_ = true;
                                                        break;
                                                    }
                                                    let _e7299_ = scan_scratch[_e7148_];
                                                    scan_scratch[_e7148_] = (_e7299_ + _e7298_);
                                                    let _e7301_ = (768u + _e7283_);
                                                    if (_e7301_ < 1024u) {
                                                    } else {
                                                        phi_20183_ = true;
                                                        break;
                                                    }
                                                    let _e7304_ = scan_scratch[_e7301_];
                                                    if _e7152_ {
                                                    } else {
                                                        phi_20183_ = true;
                                                        break;
                                                    }
                                                    let _e7305_ = scan_scratch[_e7151_];
                                                    scan_scratch[_e7151_] = (_e7305_ + _e7304_);
                                                }
                                                workgroupBarrier();
                                                phi_14209_ = (_e7280_ >> bitcast<u32>(1i));
                                            } else {
                                                phi_14209_ = u32();
                                            }
                                            let _e7310_ = phi_14209_;
                                            phi_14208_ = _e7310_;
                                            phi_20183_ = _e7188_;
                                            if !(_e7281_) {
                                                break;
                                            }
                                        }
                                        let _e7313_ = phi_20183_;
                                        if _e7313_ {
                                            break;
                                        }
                                        let _e7314_ = scan_scratch[0];
                                        let _e7315_ = bitcast<u32>(_e7314_);
                                        let _e7316_ = (_e7315_ & 2139095040u);
                                        if (_e7316_ == 2139095040u) {
                                            phi_14309_ = true;
                                        } else {
                                            phi_14309_ = (_e7316_ == 0u);
                                        }
                                        let _e7320_ = phi_14309_;
                                        let _e7323_ = scan_scratch[256];
                                        let _e7324_ = bitcast<u32>(_e7323_);
                                        let _e7325_ = (_e7324_ & 2139095040u);
                                        if (_e7325_ == 2139095040u) {
                                            phi_14327_ = true;
                                        } else {
                                            phi_14327_ = (_e7325_ == 0u);
                                        }
                                        let _e7329_ = phi_14327_;
                                        let _e7332_ = scan_scratch[512];
                                        let _e7333_ = bitcast<u32>(_e7332_);
                                        let _e7334_ = (_e7333_ & 2139095040u);
                                        if (_e7334_ == 2139095040u) {
                                            phi_14345_ = true;
                                        } else {
                                            phi_14345_ = (_e7334_ == 0u);
                                        }
                                        let _e7338_ = phi_14345_;
                                        let _e7341_ = scan_scratch[768];
                                        let _e7342_ = bitcast<u32>(_e7341_);
                                        let _e7343_ = (_e7342_ & 2139095040u);
                                        if (_e7343_ == 2139095040u) {
                                            phi_14363_ = true;
                                        } else {
                                            phi_14363_ = (_e7343_ == 0u);
                                        }
                                        let _e7347_ = phi_14363_;
                                        workgroupBarrier();
                                        if _e7229_ {
                                            let _e7351_ = (_e7234_ < _e104_);
                                            if _e7351_ {
                                                if _e7351_ {
                                                } else {
                                                    break;
                                                }
                                                param_grads.member[_e7234_] = vec4<f32>(bitcast<f32>(select(_e7315_, 0u, _e7320_)), bitcast<f32>(select(_e7324_, 0u, _e7329_)), bitcast<f32>(select(_e7333_, 0u, _e7338_)), bitcast<f32>(select(_e7342_, 0u, _e7347_)));
                                            }
                                        }
                                        if _e282_ {
                                            let _e7354_ = (_e7097_ + 2u);
                                            let _e7356_ = local_97_;
                                            let _e7359_ = local_98_;
                                            let _e7362_ = local_99_;
                                            let _e7365_ = local_100_;
                                            let _e7367_ = bitcast<u32>(_e7356_.x);
                                            let _e7368_ = (_e7367_ & 2139095040u);
                                            if (_e7368_ == 2139095040u) {
                                                phi_14403_ = true;
                                            } else {
                                                phi_14403_ = (_e7368_ == 0u);
                                            }
                                            let _e7372_ = phi_14403_;
                                            let _e7375_ = bitcast<u32>(_e7359_.y);
                                            let _e7376_ = (_e7375_ & 2139095040u);
                                            if (_e7376_ == 2139095040u) {
                                                phi_14419_ = true;
                                            } else {
                                                phi_14419_ = (_e7376_ == 0u);
                                            }
                                            let _e7380_ = phi_14419_;
                                            let _e7383_ = bitcast<u32>(_e7362_.z);
                                            let _e7384_ = (_e7383_ & 2139095040u);
                                            if (_e7384_ == 2139095040u) {
                                                phi_14435_ = true;
                                            } else {
                                                phi_14435_ = (_e7384_ == 0u);
                                            }
                                            let _e7388_ = phi_14435_;
                                            let _e7391_ = bitcast<u32>(_e7365_.w);
                                            let _e7392_ = (_e7391_ & 2139095040u);
                                            if (_e7392_ == 2139095040u) {
                                                phi_14451_ = true;
                                            } else {
                                                phi_14451_ = (_e7392_ == 0u);
                                            }
                                            let _e7396_ = phi_14451_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e7367_, 0u, _e7372_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7375_, 0u, _e7380_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7383_, 0u, _e7388_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e7391_, 0u, _e7396_));
                                            workgroupBarrier();
                                            phi_14485_ = 128u;
                                            loop {
                                                let _e7400_ = phi_14485_;
                                                let _e7401_ = (_e7400_ > 0u);
                                                if _e7401_ {
                                                    if (_e7110_ < _e7400_) {
                                                        let _e7403_ = (_e7110_ + _e7400_);
                                                        if (_e7403_ < 1024u) {
                                                        } else {
                                                            phi_20205_ = true;
                                                            break;
                                                        }
                                                        let _e7406_ = scan_scratch[_e7403_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20205_ = true;
                                                            break;
                                                        }
                                                        let _e7407_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e7407_ + _e7406_);
                                                        let _e7409_ = (256u + _e7403_);
                                                        if (_e7409_ < 1024u) {
                                                        } else {
                                                            phi_20205_ = true;
                                                            break;
                                                        }
                                                        let _e7412_ = scan_scratch[_e7409_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20205_ = true;
                                                            break;
                                                        }
                                                        let _e7413_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7413_ + _e7412_);
                                                        let _e7415_ = (512u + _e7403_);
                                                        if (_e7415_ < 1024u) {
                                                        } else {
                                                            phi_20205_ = true;
                                                            break;
                                                        }
                                                        let _e7418_ = scan_scratch[_e7415_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20205_ = true;
                                                            break;
                                                        }
                                                        let _e7419_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e7419_ + _e7418_);
                                                        let _e7421_ = (768u + _e7403_);
                                                        if (_e7421_ < 1024u) {
                                                        } else {
                                                            phi_20205_ = true;
                                                            break;
                                                        }
                                                        let _e7424_ = scan_scratch[_e7421_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20205_ = true;
                                                            break;
                                                        }
                                                        let _e7425_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e7425_ + _e7424_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14486_ = (_e7400_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14486_ = u32();
                                                }
                                                let _e7430_ = phi_14486_;
                                                phi_14485_ = _e7430_;
                                                phi_20205_ = _e7313_;
                                                if !(_e7401_) {
                                                    break;
                                                }
                                            }
                                            let _e7433_ = phi_20205_;
                                            if _e7433_ {
                                                break;
                                            }
                                            let _e7434_ = scan_scratch[0];
                                            let _e7435_ = bitcast<u32>(_e7434_);
                                            let _e7436_ = (_e7435_ & 2139095040u);
                                            if (_e7436_ == 2139095040u) {
                                                phi_14586_ = true;
                                            } else {
                                                phi_14586_ = (_e7436_ == 0u);
                                            }
                                            let _e7440_ = phi_14586_;
                                            let _e7443_ = scan_scratch[256];
                                            let _e7444_ = bitcast<u32>(_e7443_);
                                            let _e7445_ = (_e7444_ & 2139095040u);
                                            if (_e7445_ == 2139095040u) {
                                                phi_14604_ = true;
                                            } else {
                                                phi_14604_ = (_e7445_ == 0u);
                                            }
                                            let _e7449_ = phi_14604_;
                                            let _e7452_ = scan_scratch[512];
                                            let _e7453_ = bitcast<u32>(_e7452_);
                                            let _e7454_ = (_e7453_ & 2139095040u);
                                            if (_e7454_ == 2139095040u) {
                                                phi_14622_ = true;
                                            } else {
                                                phi_14622_ = (_e7454_ == 0u);
                                            }
                                            let _e7458_ = phi_14622_;
                                            let _e7461_ = scan_scratch[768];
                                            let _e7462_ = bitcast<u32>(_e7461_);
                                            let _e7463_ = (_e7462_ & 2139095040u);
                                            if (_e7463_ == 2139095040u) {
                                                phi_14640_ = true;
                                            } else {
                                                phi_14640_ = (_e7463_ == 0u);
                                            }
                                            let _e7467_ = phi_14640_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e7471_ = (_e7354_ < _e104_);
                                                if _e7471_ {
                                                    if _e7471_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7354_] = vec4<f32>(bitcast<f32>(select(_e7435_, 0u, _e7440_)), bitcast<f32>(select(_e7444_, 0u, _e7449_)), bitcast<f32>(select(_e7453_, 0u, _e7458_)), bitcast<f32>(select(_e7462_, 0u, _e7467_)));
                                                }
                                            }
                                            let _e7474_ = (_e7097_ + 3u);
                                            let _e7476_ = local_101_;
                                            let _e7479_ = local_102_;
                                            let _e7482_ = local_103_;
                                            let _e7485_ = local_104_;
                                            let _e7487_ = bitcast<u32>(_e7476_.x);
                                            let _e7488_ = (_e7487_ & 2139095040u);
                                            if (_e7488_ == 2139095040u) {
                                                phi_14677_ = true;
                                            } else {
                                                phi_14677_ = (_e7488_ == 0u);
                                            }
                                            let _e7492_ = phi_14677_;
                                            let _e7495_ = bitcast<u32>(_e7479_.y);
                                            let _e7496_ = (_e7495_ & 2139095040u);
                                            if (_e7496_ == 2139095040u) {
                                                phi_14693_ = true;
                                            } else {
                                                phi_14693_ = (_e7496_ == 0u);
                                            }
                                            let _e7500_ = phi_14693_;
                                            let _e7503_ = bitcast<u32>(_e7482_.z);
                                            let _e7504_ = (_e7503_ & 2139095040u);
                                            if (_e7504_ == 2139095040u) {
                                                phi_14709_ = true;
                                            } else {
                                                phi_14709_ = (_e7504_ == 0u);
                                            }
                                            let _e7508_ = phi_14709_;
                                            let _e7511_ = bitcast<u32>(_e7485_.w);
                                            let _e7512_ = (_e7511_ & 2139095040u);
                                            if (_e7512_ == 2139095040u) {
                                                phi_14725_ = true;
                                            } else {
                                                phi_14725_ = (_e7512_ == 0u);
                                            }
                                            let _e7516_ = phi_14725_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e7487_, 0u, _e7492_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7495_, 0u, _e7500_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7503_, 0u, _e7508_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e7511_, 0u, _e7516_));
                                            workgroupBarrier();
                                            phi_14759_ = 128u;
                                            loop {
                                                let _e7520_ = phi_14759_;
                                                let _e7521_ = (_e7520_ > 0u);
                                                if _e7521_ {
                                                    if (_e7110_ < _e7520_) {
                                                        let _e7523_ = (_e7110_ + _e7520_);
                                                        if (_e7523_ < 1024u) {
                                                        } else {
                                                            phi_20227_ = true;
                                                            break;
                                                        }
                                                        let _e7526_ = scan_scratch[_e7523_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20227_ = true;
                                                            break;
                                                        }
                                                        let _e7527_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e7527_ + _e7526_);
                                                        let _e7529_ = (256u + _e7523_);
                                                        if (_e7529_ < 1024u) {
                                                        } else {
                                                            phi_20227_ = true;
                                                            break;
                                                        }
                                                        let _e7532_ = scan_scratch[_e7529_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20227_ = true;
                                                            break;
                                                        }
                                                        let _e7533_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7533_ + _e7532_);
                                                        let _e7535_ = (512u + _e7523_);
                                                        if (_e7535_ < 1024u) {
                                                        } else {
                                                            phi_20227_ = true;
                                                            break;
                                                        }
                                                        let _e7538_ = scan_scratch[_e7535_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20227_ = true;
                                                            break;
                                                        }
                                                        let _e7539_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e7539_ + _e7538_);
                                                        let _e7541_ = (768u + _e7523_);
                                                        if (_e7541_ < 1024u) {
                                                        } else {
                                                            phi_20227_ = true;
                                                            break;
                                                        }
                                                        let _e7544_ = scan_scratch[_e7541_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20227_ = true;
                                                            break;
                                                        }
                                                        let _e7545_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e7545_ + _e7544_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14760_ = (_e7520_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14760_ = u32();
                                                }
                                                let _e7550_ = phi_14760_;
                                                phi_14759_ = _e7550_;
                                                phi_20227_ = _e7433_;
                                                if !(_e7521_) {
                                                    break;
                                                }
                                            }
                                            let _e7553_ = phi_20227_;
                                            if _e7553_ {
                                                break;
                                            }
                                            let _e7554_ = scan_scratch[0];
                                            let _e7555_ = bitcast<u32>(_e7554_);
                                            let _e7556_ = (_e7555_ & 2139095040u);
                                            if (_e7556_ == 2139095040u) {
                                                phi_14860_ = true;
                                            } else {
                                                phi_14860_ = (_e7556_ == 0u);
                                            }
                                            let _e7560_ = phi_14860_;
                                            let _e7563_ = scan_scratch[256];
                                            let _e7564_ = bitcast<u32>(_e7563_);
                                            let _e7565_ = (_e7564_ & 2139095040u);
                                            if (_e7565_ == 2139095040u) {
                                                phi_14878_ = true;
                                            } else {
                                                phi_14878_ = (_e7565_ == 0u);
                                            }
                                            let _e7569_ = phi_14878_;
                                            let _e7572_ = scan_scratch[512];
                                            let _e7573_ = bitcast<u32>(_e7572_);
                                            let _e7574_ = (_e7573_ & 2139095040u);
                                            if (_e7574_ == 2139095040u) {
                                                phi_14896_ = true;
                                            } else {
                                                phi_14896_ = (_e7574_ == 0u);
                                            }
                                            let _e7578_ = phi_14896_;
                                            let _e7581_ = scan_scratch[768];
                                            let _e7582_ = bitcast<u32>(_e7581_);
                                            let _e7583_ = (_e7582_ & 2139095040u);
                                            if (_e7583_ == 2139095040u) {
                                                phi_14914_ = true;
                                            } else {
                                                phi_14914_ = (_e7583_ == 0u);
                                            }
                                            let _e7587_ = phi_14914_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e7591_ = (_e7474_ < _e104_);
                                                if _e7591_ {
                                                    if _e7591_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7474_] = vec4<f32>(bitcast<f32>(select(_e7555_, 0u, _e7560_)), bitcast<f32>(select(_e7564_, 0u, _e7569_)), bitcast<f32>(select(_e7573_, 0u, _e7578_)), bitcast<f32>(select(_e7582_, 0u, _e7587_)));
                                                }
                                            }
                                            let _e7594_ = (_e7097_ + 4u);
                                            let _e7596_ = local_105_;
                                            let _e7599_ = local_106_;
                                            let _e7602_ = local_107_;
                                            let _e7605_ = local_108_;
                                            let _e7607_ = bitcast<u32>(_e7596_.x);
                                            let _e7608_ = (_e7607_ & 2139095040u);
                                            if (_e7608_ == 2139095040u) {
                                                phi_14951_ = true;
                                            } else {
                                                phi_14951_ = (_e7608_ == 0u);
                                            }
                                            let _e7612_ = phi_14951_;
                                            let _e7615_ = bitcast<u32>(_e7599_.y);
                                            let _e7616_ = (_e7615_ & 2139095040u);
                                            if (_e7616_ == 2139095040u) {
                                                phi_14967_ = true;
                                            } else {
                                                phi_14967_ = (_e7616_ == 0u);
                                            }
                                            let _e7620_ = phi_14967_;
                                            let _e7623_ = bitcast<u32>(_e7602_.z);
                                            let _e7624_ = (_e7623_ & 2139095040u);
                                            if (_e7624_ == 2139095040u) {
                                                phi_14983_ = true;
                                            } else {
                                                phi_14983_ = (_e7624_ == 0u);
                                            }
                                            let _e7628_ = phi_14983_;
                                            let _e7631_ = bitcast<u32>(_e7605_.w);
                                            let _e7632_ = (_e7631_ & 2139095040u);
                                            if (_e7632_ == 2139095040u) {
                                                phi_14999_ = true;
                                            } else {
                                                phi_14999_ = (_e7632_ == 0u);
                                            }
                                            let _e7636_ = phi_14999_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e7607_, 0u, _e7612_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7615_, 0u, _e7620_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7623_, 0u, _e7628_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e7631_, 0u, _e7636_));
                                            workgroupBarrier();
                                            phi_15033_ = 128u;
                                            loop {
                                                let _e7640_ = phi_15033_;
                                                let _e7641_ = (_e7640_ > 0u);
                                                if _e7641_ {
                                                    if (_e7110_ < _e7640_) {
                                                        let _e7643_ = (_e7110_ + _e7640_);
                                                        if (_e7643_ < 1024u) {
                                                        } else {
                                                            phi_20249_ = true;
                                                            break;
                                                        }
                                                        let _e7646_ = scan_scratch[_e7643_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20249_ = true;
                                                            break;
                                                        }
                                                        let _e7647_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e7647_ + _e7646_);
                                                        let _e7649_ = (256u + _e7643_);
                                                        if (_e7649_ < 1024u) {
                                                        } else {
                                                            phi_20249_ = true;
                                                            break;
                                                        }
                                                        let _e7652_ = scan_scratch[_e7649_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20249_ = true;
                                                            break;
                                                        }
                                                        let _e7653_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7653_ + _e7652_);
                                                        let _e7655_ = (512u + _e7643_);
                                                        if (_e7655_ < 1024u) {
                                                        } else {
                                                            phi_20249_ = true;
                                                            break;
                                                        }
                                                        let _e7658_ = scan_scratch[_e7655_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20249_ = true;
                                                            break;
                                                        }
                                                        let _e7659_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e7659_ + _e7658_);
                                                        let _e7661_ = (768u + _e7643_);
                                                        if (_e7661_ < 1024u) {
                                                        } else {
                                                            phi_20249_ = true;
                                                            break;
                                                        }
                                                        let _e7664_ = scan_scratch[_e7661_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20249_ = true;
                                                            break;
                                                        }
                                                        let _e7665_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e7665_ + _e7664_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15034_ = (_e7640_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15034_ = u32();
                                                }
                                                let _e7670_ = phi_15034_;
                                                phi_15033_ = _e7670_;
                                                phi_20249_ = _e7553_;
                                                if !(_e7641_) {
                                                    break;
                                                }
                                            }
                                            let _e7673_ = phi_20249_;
                                            if _e7673_ {
                                                break;
                                            }
                                            let _e7674_ = scan_scratch[0];
                                            let _e7675_ = bitcast<u32>(_e7674_);
                                            let _e7676_ = (_e7675_ & 2139095040u);
                                            if (_e7676_ == 2139095040u) {
                                                phi_15134_ = true;
                                            } else {
                                                phi_15134_ = (_e7676_ == 0u);
                                            }
                                            let _e7680_ = phi_15134_;
                                            let _e7683_ = scan_scratch[256];
                                            let _e7684_ = bitcast<u32>(_e7683_);
                                            let _e7685_ = (_e7684_ & 2139095040u);
                                            if (_e7685_ == 2139095040u) {
                                                phi_15152_ = true;
                                            } else {
                                                phi_15152_ = (_e7685_ == 0u);
                                            }
                                            let _e7689_ = phi_15152_;
                                            let _e7692_ = scan_scratch[512];
                                            let _e7693_ = bitcast<u32>(_e7692_);
                                            let _e7694_ = (_e7693_ & 2139095040u);
                                            if (_e7694_ == 2139095040u) {
                                                phi_15170_ = true;
                                            } else {
                                                phi_15170_ = (_e7694_ == 0u);
                                            }
                                            let _e7698_ = phi_15170_;
                                            let _e7701_ = scan_scratch[768];
                                            let _e7702_ = bitcast<u32>(_e7701_);
                                            let _e7703_ = (_e7702_ & 2139095040u);
                                            if (_e7703_ == 2139095040u) {
                                                phi_15188_ = true;
                                            } else {
                                                phi_15188_ = (_e7703_ == 0u);
                                            }
                                            let _e7707_ = phi_15188_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e7711_ = (_e7594_ < _e104_);
                                                if _e7711_ {
                                                    if _e7711_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7594_] = vec4<f32>(bitcast<f32>(select(_e7675_, 0u, _e7680_)), bitcast<f32>(select(_e7684_, 0u, _e7689_)), bitcast<f32>(select(_e7693_, 0u, _e7698_)), bitcast<f32>(select(_e7702_, 0u, _e7707_)));
                                                }
                                            }
                                            phi_20283_ = _e7673_;
                                        } else {
                                            phi_20283_ = _e7313_;
                                        }
                                        let _e7715_ = phi_20283_;
                                        if (_e285_ != 2u) {
                                            let _e7717_ = (_e7097_ + 5u);
                                            let _e7722_ = bitcast<u32>(_e4146_.x);
                                            let _e7723_ = (_e7722_ & 2139095040u);
                                            if (_e7723_ == 2139095040u) {
                                                phi_15229_ = true;
                                            } else {
                                                phi_15229_ = (_e7723_ == 0u);
                                            }
                                            let _e7727_ = phi_15229_;
                                            let _e7730_ = bitcast<u32>(_e4146_.y);
                                            let _e7731_ = (_e7730_ & 2139095040u);
                                            if (_e7731_ == 2139095040u) {
                                                phi_15245_ = true;
                                            } else {
                                                phi_15245_ = (_e7731_ == 0u);
                                            }
                                            let _e7735_ = phi_15245_;
                                            let _e7738_ = bitcast<u32>(_e4146_.z);
                                            let _e7739_ = (_e7738_ & 2139095040u);
                                            if (_e7739_ == 2139095040u) {
                                                phi_15261_ = true;
                                            } else {
                                                phi_15261_ = (_e7739_ == 0u);
                                            }
                                            let _e7743_ = phi_15261_;
                                            let _e7746_ = bitcast<u32>(_e4146_.w);
                                            let _e7747_ = (_e7746_ & 2139095040u);
                                            if (_e7747_ == 2139095040u) {
                                                phi_15277_ = true;
                                            } else {
                                                phi_15277_ = (_e7747_ == 0u);
                                            }
                                            let _e7751_ = phi_15277_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e7722_, 0u, _e7727_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7730_, 0u, _e7735_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7738_, 0u, _e7743_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e7746_, 0u, _e7751_));
                                            workgroupBarrier();
                                            phi_15311_ = 128u;
                                            loop {
                                                let _e7755_ = phi_15311_;
                                                let _e7756_ = (_e7755_ > 0u);
                                                if _e7756_ {
                                                    if (_e7110_ < _e7755_) {
                                                        let _e7758_ = (_e7110_ + _e7755_);
                                                        if (_e7758_ < 1024u) {
                                                        } else {
                                                            phi_20271_ = true;
                                                            break;
                                                        }
                                                        let _e7761_ = scan_scratch[_e7758_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20271_ = true;
                                                            break;
                                                        }
                                                        let _e7762_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e7762_ + _e7761_);
                                                        let _e7764_ = (256u + _e7758_);
                                                        if (_e7764_ < 1024u) {
                                                        } else {
                                                            phi_20271_ = true;
                                                            break;
                                                        }
                                                        let _e7767_ = scan_scratch[_e7764_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20271_ = true;
                                                            break;
                                                        }
                                                        let _e7768_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7768_ + _e7767_);
                                                        let _e7770_ = (512u + _e7758_);
                                                        if (_e7770_ < 1024u) {
                                                        } else {
                                                            phi_20271_ = true;
                                                            break;
                                                        }
                                                        let _e7773_ = scan_scratch[_e7770_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20271_ = true;
                                                            break;
                                                        }
                                                        let _e7774_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e7774_ + _e7773_);
                                                        let _e7776_ = (768u + _e7758_);
                                                        if (_e7776_ < 1024u) {
                                                        } else {
                                                            phi_20271_ = true;
                                                            break;
                                                        }
                                                        let _e7779_ = scan_scratch[_e7776_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20271_ = true;
                                                            break;
                                                        }
                                                        let _e7780_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e7780_ + _e7779_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15312_ = (_e7755_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15312_ = u32();
                                                }
                                                let _e7785_ = phi_15312_;
                                                phi_15311_ = _e7785_;
                                                phi_20271_ = _e7715_;
                                                if !(_e7756_) {
                                                    break;
                                                }
                                            }
                                            let _e7788_ = phi_20271_;
                                            if _e7788_ {
                                                break;
                                            }
                                            let _e7789_ = scan_scratch[0];
                                            let _e7790_ = bitcast<u32>(_e7789_);
                                            let _e7791_ = (_e7790_ & 2139095040u);
                                            if (_e7791_ == 2139095040u) {
                                                phi_15412_ = true;
                                            } else {
                                                phi_15412_ = (_e7791_ == 0u);
                                            }
                                            let _e7795_ = phi_15412_;
                                            let _e7798_ = scan_scratch[256];
                                            let _e7799_ = bitcast<u32>(_e7798_);
                                            let _e7800_ = (_e7799_ & 2139095040u);
                                            if (_e7800_ == 2139095040u) {
                                                phi_15430_ = true;
                                            } else {
                                                phi_15430_ = (_e7800_ == 0u);
                                            }
                                            let _e7804_ = phi_15430_;
                                            let _e7807_ = scan_scratch[512];
                                            let _e7808_ = bitcast<u32>(_e7807_);
                                            let _e7809_ = (_e7808_ & 2139095040u);
                                            if (_e7809_ == 2139095040u) {
                                                phi_15448_ = true;
                                            } else {
                                                phi_15448_ = (_e7809_ == 0u);
                                            }
                                            let _e7813_ = phi_15448_;
                                            let _e7816_ = scan_scratch[768];
                                            let _e7817_ = bitcast<u32>(_e7816_);
                                            let _e7818_ = (_e7817_ & 2139095040u);
                                            if (_e7818_ == 2139095040u) {
                                                phi_15466_ = true;
                                            } else {
                                                phi_15466_ = (_e7818_ == 0u);
                                            }
                                            let _e7822_ = phi_15466_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e7826_ = (_e7717_ < _e104_);
                                                if _e7826_ {
                                                    if _e7826_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7717_] = vec4<f32>(bitcast<f32>(select(_e7790_, 0u, _e7795_)), bitcast<f32>(select(_e7799_, 0u, _e7804_)), bitcast<f32>(select(_e7808_, 0u, _e7813_)), bitcast<f32>(select(_e7817_, 0u, _e7822_)));
                                                }
                                            }
                                            let _e7829_ = (_e7097_ + 6u);
                                            let _e7834_ = bitcast<u32>(_e4144_.x);
                                            let _e7835_ = (_e7834_ & 2139095040u);
                                            if (_e7835_ == 2139095040u) {
                                                phi_15503_ = true;
                                            } else {
                                                phi_15503_ = (_e7835_ == 0u);
                                            }
                                            let _e7839_ = phi_15503_;
                                            let _e7842_ = bitcast<u32>(_e4144_.y);
                                            let _e7843_ = (_e7842_ & 2139095040u);
                                            if (_e7843_ == 2139095040u) {
                                                phi_15519_ = true;
                                            } else {
                                                phi_15519_ = (_e7843_ == 0u);
                                            }
                                            let _e7847_ = phi_15519_;
                                            let _e7850_ = bitcast<u32>(_e4144_.z);
                                            let _e7851_ = (_e7850_ & 2139095040u);
                                            if (_e7851_ == 2139095040u) {
                                                phi_15535_ = true;
                                            } else {
                                                phi_15535_ = (_e7851_ == 0u);
                                            }
                                            let _e7855_ = phi_15535_;
                                            let _e7858_ = bitcast<u32>(_e4144_.w);
                                            let _e7859_ = (_e7858_ & 2139095040u);
                                            if (_e7859_ == 2139095040u) {
                                                phi_15551_ = true;
                                            } else {
                                                phi_15551_ = (_e7859_ == 0u);
                                            }
                                            let _e7863_ = phi_15551_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e7834_, 0u, _e7839_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7842_, 0u, _e7847_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7850_, 0u, _e7855_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e7858_, 0u, _e7863_));
                                            workgroupBarrier();
                                            phi_15585_ = 128u;
                                            loop {
                                                let _e7867_ = phi_15585_;
                                                let _e7868_ = (_e7867_ > 0u);
                                                if _e7868_ {
                                                    if (_e7110_ < _e7867_) {
                                                        let _e7870_ = (_e7110_ + _e7867_);
                                                        if (_e7870_ < 1024u) {
                                                        } else {
                                                            phi_20294_ = true;
                                                            break;
                                                        }
                                                        let _e7873_ = scan_scratch[_e7870_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20294_ = true;
                                                            break;
                                                        }
                                                        let _e7874_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e7874_ + _e7873_);
                                                        let _e7876_ = (256u + _e7870_);
                                                        if (_e7876_ < 1024u) {
                                                        } else {
                                                            phi_20294_ = true;
                                                            break;
                                                        }
                                                        let _e7879_ = scan_scratch[_e7876_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20294_ = true;
                                                            break;
                                                        }
                                                        let _e7880_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7880_ + _e7879_);
                                                        let _e7882_ = (512u + _e7870_);
                                                        if (_e7882_ < 1024u) {
                                                        } else {
                                                            phi_20294_ = true;
                                                            break;
                                                        }
                                                        let _e7885_ = scan_scratch[_e7882_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20294_ = true;
                                                            break;
                                                        }
                                                        let _e7886_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e7886_ + _e7885_);
                                                        let _e7888_ = (768u + _e7870_);
                                                        if (_e7888_ < 1024u) {
                                                        } else {
                                                            phi_20294_ = true;
                                                            break;
                                                        }
                                                        let _e7891_ = scan_scratch[_e7888_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20294_ = true;
                                                            break;
                                                        }
                                                        let _e7892_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e7892_ + _e7891_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15586_ = (_e7867_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15586_ = u32();
                                                }
                                                let _e7897_ = phi_15586_;
                                                phi_15585_ = _e7897_;
                                                phi_20294_ = _e7788_;
                                                if !(_e7868_) {
                                                    break;
                                                }
                                            }
                                            let _e7900_ = phi_20294_;
                                            if _e7900_ {
                                                break;
                                            }
                                            let _e7901_ = scan_scratch[0];
                                            let _e7902_ = bitcast<u32>(_e7901_);
                                            let _e7903_ = (_e7902_ & 2139095040u);
                                            if (_e7903_ == 2139095040u) {
                                                phi_15686_ = true;
                                            } else {
                                                phi_15686_ = (_e7903_ == 0u);
                                            }
                                            let _e7907_ = phi_15686_;
                                            let _e7910_ = scan_scratch[256];
                                            let _e7911_ = bitcast<u32>(_e7910_);
                                            let _e7912_ = (_e7911_ & 2139095040u);
                                            if (_e7912_ == 2139095040u) {
                                                phi_15704_ = true;
                                            } else {
                                                phi_15704_ = (_e7912_ == 0u);
                                            }
                                            let _e7916_ = phi_15704_;
                                            let _e7919_ = scan_scratch[512];
                                            let _e7920_ = bitcast<u32>(_e7919_);
                                            let _e7921_ = (_e7920_ & 2139095040u);
                                            if (_e7921_ == 2139095040u) {
                                                phi_15722_ = true;
                                            } else {
                                                phi_15722_ = (_e7921_ == 0u);
                                            }
                                            let _e7925_ = phi_15722_;
                                            let _e7928_ = scan_scratch[768];
                                            let _e7929_ = bitcast<u32>(_e7928_);
                                            let _e7930_ = (_e7929_ & 2139095040u);
                                            if (_e7930_ == 2139095040u) {
                                                phi_15740_ = true;
                                            } else {
                                                phi_15740_ = (_e7930_ == 0u);
                                            }
                                            let _e7934_ = phi_15740_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e7938_ = (_e7829_ < _e104_);
                                                if _e7938_ {
                                                    if _e7938_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7829_] = vec4<f32>(bitcast<f32>(select(_e7902_, 0u, _e7907_)), bitcast<f32>(select(_e7911_, 0u, _e7916_)), bitcast<f32>(select(_e7920_, 0u, _e7925_)), bitcast<f32>(select(_e7929_, 0u, _e7934_)));
                                                }
                                            }
                                            let _e7941_ = (_e7097_ + 7u);
                                            let _e7946_ = bitcast<u32>(_e4142_.x);
                                            let _e7947_ = (_e7946_ & 2139095040u);
                                            if (_e7947_ == 2139095040u) {
                                                phi_15777_ = true;
                                            } else {
                                                phi_15777_ = (_e7947_ == 0u);
                                            }
                                            let _e7951_ = phi_15777_;
                                            let _e7954_ = bitcast<u32>(_e4142_.y);
                                            let _e7955_ = (_e7954_ & 2139095040u);
                                            if (_e7955_ == 2139095040u) {
                                                phi_15793_ = true;
                                            } else {
                                                phi_15793_ = (_e7955_ == 0u);
                                            }
                                            let _e7959_ = phi_15793_;
                                            let _e7962_ = bitcast<u32>(_e4142_.z);
                                            let _e7963_ = (_e7962_ & 2139095040u);
                                            if (_e7963_ == 2139095040u) {
                                                phi_15809_ = true;
                                            } else {
                                                phi_15809_ = (_e7963_ == 0u);
                                            }
                                            let _e7967_ = phi_15809_;
                                            let _e7970_ = bitcast<u32>(_e4142_.w);
                                            let _e7971_ = (_e7970_ & 2139095040u);
                                            if (_e7971_ == 2139095040u) {
                                                phi_15825_ = true;
                                            } else {
                                                phi_15825_ = (_e7971_ == 0u);
                                            }
                                            let _e7975_ = phi_15825_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e7946_, 0u, _e7951_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7954_, 0u, _e7959_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7962_, 0u, _e7967_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e7970_, 0u, _e7975_));
                                            workgroupBarrier();
                                            phi_15859_ = 128u;
                                            loop {
                                                let _e7979_ = phi_15859_;
                                                let _e7980_ = (_e7979_ > 0u);
                                                if _e7980_ {
                                                    if (_e7110_ < _e7979_) {
                                                        let _e7982_ = (_e7110_ + _e7979_);
                                                        if (_e7982_ < 1024u) {
                                                        } else {
                                                            phi_20316_ = true;
                                                            break;
                                                        }
                                                        let _e7985_ = scan_scratch[_e7982_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20316_ = true;
                                                            break;
                                                        }
                                                        let _e7986_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e7986_ + _e7985_);
                                                        let _e7988_ = (256u + _e7982_);
                                                        if (_e7988_ < 1024u) {
                                                        } else {
                                                            phi_20316_ = true;
                                                            break;
                                                        }
                                                        let _e7991_ = scan_scratch[_e7988_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20316_ = true;
                                                            break;
                                                        }
                                                        let _e7992_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7992_ + _e7991_);
                                                        let _e7994_ = (512u + _e7982_);
                                                        if (_e7994_ < 1024u) {
                                                        } else {
                                                            phi_20316_ = true;
                                                            break;
                                                        }
                                                        let _e7997_ = scan_scratch[_e7994_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20316_ = true;
                                                            break;
                                                        }
                                                        let _e7998_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e7998_ + _e7997_);
                                                        let _e8000_ = (768u + _e7982_);
                                                        if (_e8000_ < 1024u) {
                                                        } else {
                                                            phi_20316_ = true;
                                                            break;
                                                        }
                                                        let _e8003_ = scan_scratch[_e8000_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20316_ = true;
                                                            break;
                                                        }
                                                        let _e8004_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e8004_ + _e8003_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15860_ = (_e7979_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15860_ = u32();
                                                }
                                                let _e8009_ = phi_15860_;
                                                phi_15859_ = _e8009_;
                                                phi_20316_ = _e7900_;
                                                if !(_e7980_) {
                                                    break;
                                                }
                                            }
                                            let _e8012_ = phi_20316_;
                                            if _e8012_ {
                                                break;
                                            }
                                            let _e8013_ = scan_scratch[0];
                                            let _e8014_ = bitcast<u32>(_e8013_);
                                            let _e8015_ = (_e8014_ & 2139095040u);
                                            if (_e8015_ == 2139095040u) {
                                                phi_15960_ = true;
                                            } else {
                                                phi_15960_ = (_e8015_ == 0u);
                                            }
                                            let _e8019_ = phi_15960_;
                                            let _e8022_ = scan_scratch[256];
                                            let _e8023_ = bitcast<u32>(_e8022_);
                                            let _e8024_ = (_e8023_ & 2139095040u);
                                            if (_e8024_ == 2139095040u) {
                                                phi_15978_ = true;
                                            } else {
                                                phi_15978_ = (_e8024_ == 0u);
                                            }
                                            let _e8028_ = phi_15978_;
                                            let _e8031_ = scan_scratch[512];
                                            let _e8032_ = bitcast<u32>(_e8031_);
                                            let _e8033_ = (_e8032_ & 2139095040u);
                                            if (_e8033_ == 2139095040u) {
                                                phi_15996_ = true;
                                            } else {
                                                phi_15996_ = (_e8033_ == 0u);
                                            }
                                            let _e8037_ = phi_15996_;
                                            let _e8040_ = scan_scratch[768];
                                            let _e8041_ = bitcast<u32>(_e8040_);
                                            let _e8042_ = (_e8041_ & 2139095040u);
                                            if (_e8042_ == 2139095040u) {
                                                phi_16014_ = true;
                                            } else {
                                                phi_16014_ = (_e8042_ == 0u);
                                            }
                                            let _e8046_ = phi_16014_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e8050_ = (_e7941_ < _e104_);
                                                if _e8050_ {
                                                    if _e8050_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7941_] = vec4<f32>(bitcast<f32>(select(_e8014_, 0u, _e8019_)), bitcast<f32>(select(_e8023_, 0u, _e8028_)), bitcast<f32>(select(_e8032_, 0u, _e8037_)), bitcast<f32>(select(_e8041_, 0u, _e8046_)));
                                                }
                                            }
                                            let _e8054_ = (_e7097_ + 8u);
                                            let _e8059_ = bitcast<u32>(_e4150_[0].x);
                                            let _e8060_ = (_e8059_ & 2139095040u);
                                            if (_e8060_ == 2139095040u) {
                                                phi_16052_ = true;
                                            } else {
                                                phi_16052_ = (_e8060_ == 0u);
                                            }
                                            let _e8064_ = phi_16052_;
                                            let _e8067_ = bitcast<u32>(_e4150_[0].y);
                                            let _e8068_ = (_e8067_ & 2139095040u);
                                            if (_e8068_ == 2139095040u) {
                                                phi_16068_ = true;
                                            } else {
                                                phi_16068_ = (_e8068_ == 0u);
                                            }
                                            let _e8072_ = phi_16068_;
                                            let _e8075_ = bitcast<u32>(_e4150_[0].z);
                                            let _e8076_ = (_e8075_ & 2139095040u);
                                            if (_e8076_ == 2139095040u) {
                                                phi_16084_ = true;
                                            } else {
                                                phi_16084_ = (_e8076_ == 0u);
                                            }
                                            let _e8080_ = phi_16084_;
                                            let _e8083_ = bitcast<u32>(_e4150_[0].w);
                                            let _e8084_ = (_e8083_ & 2139095040u);
                                            if (_e8084_ == 2139095040u) {
                                                phi_16100_ = true;
                                            } else {
                                                phi_16100_ = (_e8084_ == 0u);
                                            }
                                            let _e8088_ = phi_16100_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e8059_, 0u, _e8064_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8067_, 0u, _e8072_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8075_, 0u, _e8080_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e8083_, 0u, _e8088_));
                                            workgroupBarrier();
                                            phi_16134_ = 128u;
                                            loop {
                                                let _e8092_ = phi_16134_;
                                                let _e8093_ = (_e8092_ > 0u);
                                                if _e8093_ {
                                                    if (_e7110_ < _e8092_) {
                                                        let _e8095_ = (_e7110_ + _e8092_);
                                                        if (_e8095_ < 1024u) {
                                                        } else {
                                                            phi_20338_ = true;
                                                            break;
                                                        }
                                                        let _e8098_ = scan_scratch[_e8095_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20338_ = true;
                                                            break;
                                                        }
                                                        let _e8099_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8099_ + _e8098_);
                                                        let _e8101_ = (256u + _e8095_);
                                                        if (_e8101_ < 1024u) {
                                                        } else {
                                                            phi_20338_ = true;
                                                            break;
                                                        }
                                                        let _e8104_ = scan_scratch[_e8101_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20338_ = true;
                                                            break;
                                                        }
                                                        let _e8105_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8105_ + _e8104_);
                                                        let _e8107_ = (512u + _e8095_);
                                                        if (_e8107_ < 1024u) {
                                                        } else {
                                                            phi_20338_ = true;
                                                            break;
                                                        }
                                                        let _e8110_ = scan_scratch[_e8107_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20338_ = true;
                                                            break;
                                                        }
                                                        let _e8111_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8111_ + _e8110_);
                                                        let _e8113_ = (768u + _e8095_);
                                                        if (_e8113_ < 1024u) {
                                                        } else {
                                                            phi_20338_ = true;
                                                            break;
                                                        }
                                                        let _e8116_ = scan_scratch[_e8113_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20338_ = true;
                                                            break;
                                                        }
                                                        let _e8117_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e8117_ + _e8116_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16135_ = (_e8092_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16135_ = u32();
                                                }
                                                let _e8122_ = phi_16135_;
                                                phi_16134_ = _e8122_;
                                                phi_20338_ = _e8012_;
                                                if !(_e8093_) {
                                                    break;
                                                }
                                            }
                                            let _e8125_ = phi_20338_;
                                            if _e8125_ {
                                                break;
                                            }
                                            let _e8126_ = scan_scratch[0];
                                            let _e8127_ = bitcast<u32>(_e8126_);
                                            let _e8128_ = (_e8127_ & 2139095040u);
                                            if (_e8128_ == 2139095040u) {
                                                phi_16235_ = true;
                                            } else {
                                                phi_16235_ = (_e8128_ == 0u);
                                            }
                                            let _e8132_ = phi_16235_;
                                            let _e8135_ = scan_scratch[256];
                                            let _e8136_ = bitcast<u32>(_e8135_);
                                            let _e8137_ = (_e8136_ & 2139095040u);
                                            if (_e8137_ == 2139095040u) {
                                                phi_16253_ = true;
                                            } else {
                                                phi_16253_ = (_e8137_ == 0u);
                                            }
                                            let _e8141_ = phi_16253_;
                                            let _e8144_ = scan_scratch[512];
                                            let _e8145_ = bitcast<u32>(_e8144_);
                                            let _e8146_ = (_e8145_ & 2139095040u);
                                            if (_e8146_ == 2139095040u) {
                                                phi_16271_ = true;
                                            } else {
                                                phi_16271_ = (_e8146_ == 0u);
                                            }
                                            let _e8150_ = phi_16271_;
                                            let _e8153_ = scan_scratch[768];
                                            let _e8154_ = bitcast<u32>(_e8153_);
                                            let _e8155_ = (_e8154_ & 2139095040u);
                                            if (_e8155_ == 2139095040u) {
                                                phi_16289_ = true;
                                            } else {
                                                phi_16289_ = (_e8155_ == 0u);
                                            }
                                            let _e8159_ = phi_16289_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e8163_ = (_e8054_ < _e104_);
                                                if _e8163_ {
                                                    if _e8163_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8054_] = vec4<f32>(bitcast<f32>(select(_e8127_, 0u, _e8132_)), bitcast<f32>(select(_e8136_, 0u, _e8141_)), bitcast<f32>(select(_e8145_, 0u, _e8150_)), bitcast<f32>(select(_e8154_, 0u, _e8159_)));
                                                }
                                            }
                                            let _e8167_ = (_e7097_ + 9u);
                                            let _e8172_ = bitcast<u32>(_e4150_[1].x);
                                            let _e8173_ = (_e8172_ & 2139095040u);
                                            if (_e8173_ == 2139095040u) {
                                                phi_16327_ = true;
                                            } else {
                                                phi_16327_ = (_e8173_ == 0u);
                                            }
                                            let _e8177_ = phi_16327_;
                                            let _e8180_ = bitcast<u32>(_e4150_[1].y);
                                            let _e8181_ = (_e8180_ & 2139095040u);
                                            if (_e8181_ == 2139095040u) {
                                                phi_16343_ = true;
                                            } else {
                                                phi_16343_ = (_e8181_ == 0u);
                                            }
                                            let _e8185_ = phi_16343_;
                                            let _e8188_ = bitcast<u32>(_e4150_[1].z);
                                            let _e8189_ = (_e8188_ & 2139095040u);
                                            if (_e8189_ == 2139095040u) {
                                                phi_16359_ = true;
                                            } else {
                                                phi_16359_ = (_e8189_ == 0u);
                                            }
                                            let _e8193_ = phi_16359_;
                                            let _e8196_ = bitcast<u32>(_e4150_[1].w);
                                            let _e8197_ = (_e8196_ & 2139095040u);
                                            if (_e8197_ == 2139095040u) {
                                                phi_16375_ = true;
                                            } else {
                                                phi_16375_ = (_e8197_ == 0u);
                                            }
                                            let _e8201_ = phi_16375_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e8172_, 0u, _e8177_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8180_, 0u, _e8185_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8188_, 0u, _e8193_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e8196_, 0u, _e8201_));
                                            workgroupBarrier();
                                            phi_16409_ = 128u;
                                            loop {
                                                let _e8205_ = phi_16409_;
                                                let _e8206_ = (_e8205_ > 0u);
                                                if _e8206_ {
                                                    if (_e7110_ < _e8205_) {
                                                        let _e8208_ = (_e7110_ + _e8205_);
                                                        if (_e8208_ < 1024u) {
                                                        } else {
                                                            phi_20360_ = true;
                                                            break;
                                                        }
                                                        let _e8211_ = scan_scratch[_e8208_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20360_ = true;
                                                            break;
                                                        }
                                                        let _e8212_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8212_ + _e8211_);
                                                        let _e8214_ = (256u + _e8208_);
                                                        if (_e8214_ < 1024u) {
                                                        } else {
                                                            phi_20360_ = true;
                                                            break;
                                                        }
                                                        let _e8217_ = scan_scratch[_e8214_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20360_ = true;
                                                            break;
                                                        }
                                                        let _e8218_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8218_ + _e8217_);
                                                        let _e8220_ = (512u + _e8208_);
                                                        if (_e8220_ < 1024u) {
                                                        } else {
                                                            phi_20360_ = true;
                                                            break;
                                                        }
                                                        let _e8223_ = scan_scratch[_e8220_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20360_ = true;
                                                            break;
                                                        }
                                                        let _e8224_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8224_ + _e8223_);
                                                        let _e8226_ = (768u + _e8208_);
                                                        if (_e8226_ < 1024u) {
                                                        } else {
                                                            phi_20360_ = true;
                                                            break;
                                                        }
                                                        let _e8229_ = scan_scratch[_e8226_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20360_ = true;
                                                            break;
                                                        }
                                                        let _e8230_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e8230_ + _e8229_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16410_ = (_e8205_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16410_ = u32();
                                                }
                                                let _e8235_ = phi_16410_;
                                                phi_16409_ = _e8235_;
                                                phi_20360_ = _e8125_;
                                                if !(_e8206_) {
                                                    break;
                                                }
                                            }
                                            let _e8238_ = phi_20360_;
                                            if _e8238_ {
                                                break;
                                            }
                                            let _e8239_ = scan_scratch[0];
                                            let _e8240_ = bitcast<u32>(_e8239_);
                                            let _e8241_ = (_e8240_ & 2139095040u);
                                            if (_e8241_ == 2139095040u) {
                                                phi_16510_ = true;
                                            } else {
                                                phi_16510_ = (_e8241_ == 0u);
                                            }
                                            let _e8245_ = phi_16510_;
                                            let _e8248_ = scan_scratch[256];
                                            let _e8249_ = bitcast<u32>(_e8248_);
                                            let _e8250_ = (_e8249_ & 2139095040u);
                                            if (_e8250_ == 2139095040u) {
                                                phi_16528_ = true;
                                            } else {
                                                phi_16528_ = (_e8250_ == 0u);
                                            }
                                            let _e8254_ = phi_16528_;
                                            let _e8257_ = scan_scratch[512];
                                            let _e8258_ = bitcast<u32>(_e8257_);
                                            let _e8259_ = (_e8258_ & 2139095040u);
                                            if (_e8259_ == 2139095040u) {
                                                phi_16546_ = true;
                                            } else {
                                                phi_16546_ = (_e8259_ == 0u);
                                            }
                                            let _e8263_ = phi_16546_;
                                            let _e8266_ = scan_scratch[768];
                                            let _e8267_ = bitcast<u32>(_e8266_);
                                            let _e8268_ = (_e8267_ & 2139095040u);
                                            if (_e8268_ == 2139095040u) {
                                                phi_16564_ = true;
                                            } else {
                                                phi_16564_ = (_e8268_ == 0u);
                                            }
                                            let _e8272_ = phi_16564_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e8276_ = (_e8167_ < _e104_);
                                                if _e8276_ {
                                                    if _e8276_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8167_] = vec4<f32>(bitcast<f32>(select(_e8240_, 0u, _e8245_)), bitcast<f32>(select(_e8249_, 0u, _e8254_)), bitcast<f32>(select(_e8258_, 0u, _e8263_)), bitcast<f32>(select(_e8267_, 0u, _e8272_)));
                                                }
                                            }
                                            let _e8280_ = (_e7097_ + 10u);
                                            let _e8285_ = bitcast<u32>(_e4150_[2].x);
                                            let _e8286_ = (_e8285_ & 2139095040u);
                                            if (_e8286_ == 2139095040u) {
                                                phi_16602_ = true;
                                            } else {
                                                phi_16602_ = (_e8286_ == 0u);
                                            }
                                            let _e8290_ = phi_16602_;
                                            let _e8293_ = bitcast<u32>(_e4150_[2].y);
                                            let _e8294_ = (_e8293_ & 2139095040u);
                                            if (_e8294_ == 2139095040u) {
                                                phi_16618_ = true;
                                            } else {
                                                phi_16618_ = (_e8294_ == 0u);
                                            }
                                            let _e8298_ = phi_16618_;
                                            let _e8301_ = bitcast<u32>(_e4150_[2].z);
                                            let _e8302_ = (_e8301_ & 2139095040u);
                                            if (_e8302_ == 2139095040u) {
                                                phi_16634_ = true;
                                            } else {
                                                phi_16634_ = (_e8302_ == 0u);
                                            }
                                            let _e8306_ = phi_16634_;
                                            let _e8309_ = bitcast<u32>(_e4150_[2].w);
                                            let _e8310_ = (_e8309_ & 2139095040u);
                                            if (_e8310_ == 2139095040u) {
                                                phi_16650_ = true;
                                            } else {
                                                phi_16650_ = (_e8310_ == 0u);
                                            }
                                            let _e8314_ = phi_16650_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e8285_, 0u, _e8290_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8293_, 0u, _e8298_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8301_, 0u, _e8306_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e8309_, 0u, _e8314_));
                                            workgroupBarrier();
                                            phi_16684_ = 128u;
                                            loop {
                                                let _e8318_ = phi_16684_;
                                                let _e8319_ = (_e8318_ > 0u);
                                                if _e8319_ {
                                                    if (_e7110_ < _e8318_) {
                                                        let _e8321_ = (_e7110_ + _e8318_);
                                                        if (_e8321_ < 1024u) {
                                                        } else {
                                                            phi_20382_ = true;
                                                            break;
                                                        }
                                                        let _e8324_ = scan_scratch[_e8321_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20382_ = true;
                                                            break;
                                                        }
                                                        let _e8325_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8325_ + _e8324_);
                                                        let _e8327_ = (256u + _e8321_);
                                                        if (_e8327_ < 1024u) {
                                                        } else {
                                                            phi_20382_ = true;
                                                            break;
                                                        }
                                                        let _e8330_ = scan_scratch[_e8327_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20382_ = true;
                                                            break;
                                                        }
                                                        let _e8331_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8331_ + _e8330_);
                                                        let _e8333_ = (512u + _e8321_);
                                                        if (_e8333_ < 1024u) {
                                                        } else {
                                                            phi_20382_ = true;
                                                            break;
                                                        }
                                                        let _e8336_ = scan_scratch[_e8333_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20382_ = true;
                                                            break;
                                                        }
                                                        let _e8337_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8337_ + _e8336_);
                                                        let _e8339_ = (768u + _e8321_);
                                                        if (_e8339_ < 1024u) {
                                                        } else {
                                                            phi_20382_ = true;
                                                            break;
                                                        }
                                                        let _e8342_ = scan_scratch[_e8339_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20382_ = true;
                                                            break;
                                                        }
                                                        let _e8343_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e8343_ + _e8342_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16685_ = (_e8318_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16685_ = u32();
                                                }
                                                let _e8348_ = phi_16685_;
                                                phi_16684_ = _e8348_;
                                                phi_20382_ = _e8238_;
                                                if !(_e8319_) {
                                                    break;
                                                }
                                            }
                                            let _e8351_ = phi_20382_;
                                            if _e8351_ {
                                                break;
                                            }
                                            let _e8352_ = scan_scratch[0];
                                            let _e8353_ = bitcast<u32>(_e8352_);
                                            let _e8354_ = (_e8353_ & 2139095040u);
                                            if (_e8354_ == 2139095040u) {
                                                phi_16785_ = true;
                                            } else {
                                                phi_16785_ = (_e8354_ == 0u);
                                            }
                                            let _e8358_ = phi_16785_;
                                            let _e8361_ = scan_scratch[256];
                                            let _e8362_ = bitcast<u32>(_e8361_);
                                            let _e8363_ = (_e8362_ & 2139095040u);
                                            if (_e8363_ == 2139095040u) {
                                                phi_16803_ = true;
                                            } else {
                                                phi_16803_ = (_e8363_ == 0u);
                                            }
                                            let _e8367_ = phi_16803_;
                                            let _e8370_ = scan_scratch[512];
                                            let _e8371_ = bitcast<u32>(_e8370_);
                                            let _e8372_ = (_e8371_ & 2139095040u);
                                            if (_e8372_ == 2139095040u) {
                                                phi_16821_ = true;
                                            } else {
                                                phi_16821_ = (_e8372_ == 0u);
                                            }
                                            let _e8376_ = phi_16821_;
                                            let _e8379_ = scan_scratch[768];
                                            let _e8380_ = bitcast<u32>(_e8379_);
                                            let _e8381_ = (_e8380_ & 2139095040u);
                                            if (_e8381_ == 2139095040u) {
                                                phi_16839_ = true;
                                            } else {
                                                phi_16839_ = (_e8381_ == 0u);
                                            }
                                            let _e8385_ = phi_16839_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e8389_ = (_e8280_ < _e104_);
                                                if _e8389_ {
                                                    if _e8389_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8280_] = vec4<f32>(bitcast<f32>(select(_e8353_, 0u, _e8358_)), bitcast<f32>(select(_e8362_, 0u, _e8367_)), bitcast<f32>(select(_e8371_, 0u, _e8376_)), bitcast<f32>(select(_e8380_, 0u, _e8385_)));
                                                }
                                            }
                                            let _e8393_ = (_e7097_ + 11u);
                                            let _e8398_ = bitcast<u32>(_e4150_[3].x);
                                            let _e8399_ = (_e8398_ & 2139095040u);
                                            if (_e8399_ == 2139095040u) {
                                                phi_16877_ = true;
                                            } else {
                                                phi_16877_ = (_e8399_ == 0u);
                                            }
                                            let _e8403_ = phi_16877_;
                                            let _e8406_ = bitcast<u32>(_e4150_[3].y);
                                            let _e8407_ = (_e8406_ & 2139095040u);
                                            if (_e8407_ == 2139095040u) {
                                                phi_16893_ = true;
                                            } else {
                                                phi_16893_ = (_e8407_ == 0u);
                                            }
                                            let _e8411_ = phi_16893_;
                                            let _e8414_ = bitcast<u32>(_e4150_[3].z);
                                            let _e8415_ = (_e8414_ & 2139095040u);
                                            if (_e8415_ == 2139095040u) {
                                                phi_16909_ = true;
                                            } else {
                                                phi_16909_ = (_e8415_ == 0u);
                                            }
                                            let _e8419_ = phi_16909_;
                                            let _e8422_ = bitcast<u32>(_e4150_[3].w);
                                            let _e8423_ = (_e8422_ & 2139095040u);
                                            if (_e8423_ == 2139095040u) {
                                                phi_16925_ = true;
                                            } else {
                                                phi_16925_ = (_e8423_ == 0u);
                                            }
                                            let _e8427_ = phi_16925_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e8398_, 0u, _e8403_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8406_, 0u, _e8411_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8414_, 0u, _e8419_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e8422_, 0u, _e8427_));
                                            workgroupBarrier();
                                            phi_16959_ = 128u;
                                            loop {
                                                let _e8431_ = phi_16959_;
                                                let _e8432_ = (_e8431_ > 0u);
                                                if _e8432_ {
                                                    if (_e7110_ < _e8431_) {
                                                        let _e8434_ = (_e7110_ + _e8431_);
                                                        if (_e8434_ < 1024u) {
                                                        } else {
                                                            phi_20404_ = true;
                                                            break;
                                                        }
                                                        let _e8437_ = scan_scratch[_e8434_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20404_ = true;
                                                            break;
                                                        }
                                                        let _e8438_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8438_ + _e8437_);
                                                        let _e8440_ = (256u + _e8434_);
                                                        if (_e8440_ < 1024u) {
                                                        } else {
                                                            phi_20404_ = true;
                                                            break;
                                                        }
                                                        let _e8443_ = scan_scratch[_e8440_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20404_ = true;
                                                            break;
                                                        }
                                                        let _e8444_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8444_ + _e8443_);
                                                        let _e8446_ = (512u + _e8434_);
                                                        if (_e8446_ < 1024u) {
                                                        } else {
                                                            phi_20404_ = true;
                                                            break;
                                                        }
                                                        let _e8449_ = scan_scratch[_e8446_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20404_ = true;
                                                            break;
                                                        }
                                                        let _e8450_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8450_ + _e8449_);
                                                        let _e8452_ = (768u + _e8434_);
                                                        if (_e8452_ < 1024u) {
                                                        } else {
                                                            phi_20404_ = true;
                                                            break;
                                                        }
                                                        let _e8455_ = scan_scratch[_e8452_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20404_ = true;
                                                            break;
                                                        }
                                                        let _e8456_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e8456_ + _e8455_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16960_ = (_e8431_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16960_ = u32();
                                                }
                                                let _e8461_ = phi_16960_;
                                                phi_16959_ = _e8461_;
                                                phi_20404_ = _e8351_;
                                                if !(_e8432_) {
                                                    break;
                                                }
                                            }
                                            let _e8464_ = phi_20404_;
                                            if _e8464_ {
                                                break;
                                            }
                                            let _e8465_ = scan_scratch[0];
                                            let _e8466_ = bitcast<u32>(_e8465_);
                                            let _e8467_ = (_e8466_ & 2139095040u);
                                            if (_e8467_ == 2139095040u) {
                                                phi_17060_ = true;
                                            } else {
                                                phi_17060_ = (_e8467_ == 0u);
                                            }
                                            let _e8471_ = phi_17060_;
                                            let _e8474_ = scan_scratch[256];
                                            let _e8475_ = bitcast<u32>(_e8474_);
                                            let _e8476_ = (_e8475_ & 2139095040u);
                                            if (_e8476_ == 2139095040u) {
                                                phi_17078_ = true;
                                            } else {
                                                phi_17078_ = (_e8476_ == 0u);
                                            }
                                            let _e8480_ = phi_17078_;
                                            let _e8483_ = scan_scratch[512];
                                            let _e8484_ = bitcast<u32>(_e8483_);
                                            let _e8485_ = (_e8484_ & 2139095040u);
                                            if (_e8485_ == 2139095040u) {
                                                phi_17096_ = true;
                                            } else {
                                                phi_17096_ = (_e8485_ == 0u);
                                            }
                                            let _e8489_ = phi_17096_;
                                            let _e8492_ = scan_scratch[768];
                                            let _e8493_ = bitcast<u32>(_e8492_);
                                            let _e8494_ = (_e8493_ & 2139095040u);
                                            if (_e8494_ == 2139095040u) {
                                                phi_17114_ = true;
                                            } else {
                                                phi_17114_ = (_e8494_ == 0u);
                                            }
                                            let _e8498_ = phi_17114_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e8502_ = (_e8393_ < _e104_);
                                                if _e8502_ {
                                                    if _e8502_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8393_] = vec4<f32>(bitcast<f32>(select(_e8466_, 0u, _e8471_)), bitcast<f32>(select(_e8475_, 0u, _e8480_)), bitcast<f32>(select(_e8484_, 0u, _e8489_)), bitcast<f32>(select(_e8493_, 0u, _e8498_)));
                                                }
                                            }
                                            let _e8505_ = (_e7097_ + 12u);
                                            let _e8506_ = bitcast<u32>(_e4148_);
                                            let _e8507_ = (_e8506_ & 2139095040u);
                                            if (_e8507_ == 2139095040u) {
                                                phi_17147_ = true;
                                            } else {
                                                phi_17147_ = (_e8507_ == 0u);
                                            }
                                            let _e8511_ = phi_17147_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e8506_, 0u, _e8511_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = 0f;
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = 0f;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = 0f;
                                            workgroupBarrier();
                                            phi_17229_ = 128u;
                                            loop {
                                                let _e8515_ = phi_17229_;
                                                let _e8516_ = (_e8515_ > 0u);
                                                if _e8516_ {
                                                    if (_e7110_ < _e8515_) {
                                                        let _e8518_ = (_e7110_ + _e8515_);
                                                        if (_e8518_ < 1024u) {
                                                        } else {
                                                            phi_20426_ = true;
                                                            break;
                                                        }
                                                        let _e8521_ = scan_scratch[_e8518_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20426_ = true;
                                                            break;
                                                        }
                                                        let _e8522_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8522_ + _e8521_);
                                                        let _e8524_ = (256u + _e8518_);
                                                        if (_e8524_ < 1024u) {
                                                        } else {
                                                            phi_20426_ = true;
                                                            break;
                                                        }
                                                        let _e8527_ = scan_scratch[_e8524_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20426_ = true;
                                                            break;
                                                        }
                                                        let _e8528_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8528_ + _e8527_);
                                                        let _e8530_ = (512u + _e8518_);
                                                        if (_e8530_ < 1024u) {
                                                        } else {
                                                            phi_20426_ = true;
                                                            break;
                                                        }
                                                        let _e8533_ = scan_scratch[_e8530_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20426_ = true;
                                                            break;
                                                        }
                                                        let _e8534_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8534_ + _e8533_);
                                                        let _e8536_ = (768u + _e8518_);
                                                        if (_e8536_ < 1024u) {
                                                        } else {
                                                            phi_20426_ = true;
                                                            break;
                                                        }
                                                        let _e8539_ = scan_scratch[_e8536_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20426_ = true;
                                                            break;
                                                        }
                                                        let _e8540_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e8540_ + _e8539_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17230_ = (_e8515_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17230_ = u32();
                                                }
                                                let _e8545_ = phi_17230_;
                                                phi_17229_ = _e8545_;
                                                phi_20426_ = _e8464_;
                                                if !(_e8516_) {
                                                    break;
                                                }
                                            }
                                            let _e8548_ = phi_20426_;
                                            if _e8548_ {
                                                break;
                                            }
                                            let _e8549_ = scan_scratch[0];
                                            let _e8550_ = bitcast<u32>(_e8549_);
                                            let _e8551_ = (_e8550_ & 2139095040u);
                                            if (_e8551_ == 2139095040u) {
                                                phi_17330_ = true;
                                            } else {
                                                phi_17330_ = (_e8551_ == 0u);
                                            }
                                            let _e8555_ = phi_17330_;
                                            let _e8558_ = scan_scratch[256];
                                            let _e8559_ = bitcast<u32>(_e8558_);
                                            let _e8560_ = (_e8559_ & 2139095040u);
                                            if (_e8560_ == 2139095040u) {
                                                phi_17348_ = true;
                                            } else {
                                                phi_17348_ = (_e8560_ == 0u);
                                            }
                                            let _e8564_ = phi_17348_;
                                            let _e8567_ = scan_scratch[512];
                                            let _e8568_ = bitcast<u32>(_e8567_);
                                            let _e8569_ = (_e8568_ & 2139095040u);
                                            if (_e8569_ == 2139095040u) {
                                                phi_17366_ = true;
                                            } else {
                                                phi_17366_ = (_e8569_ == 0u);
                                            }
                                            let _e8573_ = phi_17366_;
                                            let _e8576_ = scan_scratch[768];
                                            let _e8577_ = bitcast<u32>(_e8576_);
                                            let _e8578_ = (_e8577_ & 2139095040u);
                                            if (_e8578_ == 2139095040u) {
                                                phi_17384_ = true;
                                            } else {
                                                phi_17384_ = (_e8578_ == 0u);
                                            }
                                            let _e8582_ = phi_17384_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e8586_ = (_e8505_ < _e104_);
                                                if _e8586_ {
                                                    if _e8586_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8505_] = vec4<f32>(bitcast<f32>(select(_e8550_, 0u, _e8555_)), bitcast<f32>(select(_e8559_, 0u, _e8564_)), bitcast<f32>(select(_e8568_, 0u, _e8573_)), bitcast<f32>(select(_e8577_, 0u, _e8582_)));
                                                }
                                            }
                                            phi_20460_ = _e8548_;
                                        } else {
                                            phi_20460_ = _e7715_;
                                        }
                                        let _e8590_ = phi_20460_;
                                        if (_e285_ == 0u) {
                                            let _e8592_ = (_e7097_ + 13u);
                                            let _e8597_ = bitcast<u32>(_e7094_.x);
                                            let _e8598_ = (_e8597_ & 2139095040u);
                                            if (_e8598_ == 2139095040u) {
                                                phi_17425_ = true;
                                            } else {
                                                phi_17425_ = (_e8598_ == 0u);
                                            }
                                            let _e8602_ = phi_17425_;
                                            let _e8605_ = bitcast<u32>(_e7094_.y);
                                            let _e8606_ = (_e8605_ & 2139095040u);
                                            if (_e8606_ == 2139095040u) {
                                                phi_17441_ = true;
                                            } else {
                                                phi_17441_ = (_e8606_ == 0u);
                                            }
                                            let _e8610_ = phi_17441_;
                                            let _e8613_ = bitcast<u32>(_e7094_.z);
                                            let _e8614_ = (_e8613_ & 2139095040u);
                                            if (_e8614_ == 2139095040u) {
                                                phi_17457_ = true;
                                            } else {
                                                phi_17457_ = (_e8614_ == 0u);
                                            }
                                            let _e8618_ = phi_17457_;
                                            let _e8621_ = bitcast<u32>(_e7094_.w);
                                            let _e8622_ = (_e8621_ & 2139095040u);
                                            if (_e8622_ == 2139095040u) {
                                                phi_17473_ = true;
                                            } else {
                                                phi_17473_ = (_e8622_ == 0u);
                                            }
                                            let _e8626_ = phi_17473_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e8597_, 0u, _e8602_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8605_, 0u, _e8610_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8613_, 0u, _e8618_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e8621_, 0u, _e8626_));
                                            workgroupBarrier();
                                            phi_17507_ = 128u;
                                            loop {
                                                let _e8630_ = phi_17507_;
                                                let _e8631_ = (_e8630_ > 0u);
                                                if _e8631_ {
                                                    if (_e7110_ < _e8630_) {
                                                        let _e8633_ = (_e7110_ + _e8630_);
                                                        if (_e8633_ < 1024u) {
                                                        } else {
                                                            phi_20448_ = true;
                                                            break;
                                                        }
                                                        let _e8636_ = scan_scratch[_e8633_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20448_ = true;
                                                            break;
                                                        }
                                                        let _e8637_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8637_ + _e8636_);
                                                        let _e8639_ = (256u + _e8633_);
                                                        if (_e8639_ < 1024u) {
                                                        } else {
                                                            phi_20448_ = true;
                                                            break;
                                                        }
                                                        let _e8642_ = scan_scratch[_e8639_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20448_ = true;
                                                            break;
                                                        }
                                                        let _e8643_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8643_ + _e8642_);
                                                        let _e8645_ = (512u + _e8633_);
                                                        if (_e8645_ < 1024u) {
                                                        } else {
                                                            phi_20448_ = true;
                                                            break;
                                                        }
                                                        let _e8648_ = scan_scratch[_e8645_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20448_ = true;
                                                            break;
                                                        }
                                                        let _e8649_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8649_ + _e8648_);
                                                        let _e8651_ = (768u + _e8633_);
                                                        if (_e8651_ < 1024u) {
                                                        } else {
                                                            phi_20448_ = true;
                                                            break;
                                                        }
                                                        let _e8654_ = scan_scratch[_e8651_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20448_ = true;
                                                            break;
                                                        }
                                                        let _e8655_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e8655_ + _e8654_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17508_ = (_e8630_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17508_ = u32();
                                                }
                                                let _e8660_ = phi_17508_;
                                                phi_17507_ = _e8660_;
                                                phi_20448_ = _e8590_;
                                                if !(_e8631_) {
                                                    break;
                                                }
                                            }
                                            let _e8663_ = phi_20448_;
                                            if _e8663_ {
                                                break;
                                            }
                                            let _e8664_ = scan_scratch[0];
                                            let _e8665_ = bitcast<u32>(_e8664_);
                                            let _e8666_ = (_e8665_ & 2139095040u);
                                            if (_e8666_ == 2139095040u) {
                                                phi_17608_ = true;
                                            } else {
                                                phi_17608_ = (_e8666_ == 0u);
                                            }
                                            let _e8670_ = phi_17608_;
                                            let _e8673_ = scan_scratch[256];
                                            let _e8674_ = bitcast<u32>(_e8673_);
                                            let _e8675_ = (_e8674_ & 2139095040u);
                                            if (_e8675_ == 2139095040u) {
                                                phi_17626_ = true;
                                            } else {
                                                phi_17626_ = (_e8675_ == 0u);
                                            }
                                            let _e8679_ = phi_17626_;
                                            let _e8682_ = scan_scratch[512];
                                            let _e8683_ = bitcast<u32>(_e8682_);
                                            let _e8684_ = (_e8683_ & 2139095040u);
                                            if (_e8684_ == 2139095040u) {
                                                phi_17644_ = true;
                                            } else {
                                                phi_17644_ = (_e8684_ == 0u);
                                            }
                                            let _e8688_ = phi_17644_;
                                            let _e8691_ = scan_scratch[768];
                                            let _e8692_ = bitcast<u32>(_e8691_);
                                            let _e8693_ = (_e8692_ & 2139095040u);
                                            if (_e8693_ == 2139095040u) {
                                                phi_17662_ = true;
                                            } else {
                                                phi_17662_ = (_e8693_ == 0u);
                                            }
                                            let _e8697_ = phi_17662_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e8701_ = (_e8592_ < _e104_);
                                                if _e8701_ {
                                                    if _e8701_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8592_] = vec4<f32>(bitcast<f32>(select(_e8665_, 0u, _e8670_)), bitcast<f32>(select(_e8674_, 0u, _e8679_)), bitcast<f32>(select(_e8683_, 0u, _e8688_)), bitcast<f32>(select(_e8692_, 0u, _e8697_)));
                                                }
                                            }
                                            let _e8704_ = (_e7097_ + 14u);
                                            let _e8709_ = bitcast<u32>(_e7092_.x);
                                            let _e8710_ = (_e8709_ & 2139095040u);
                                            if (_e8710_ == 2139095040u) {
                                                phi_17699_ = true;
                                            } else {
                                                phi_17699_ = (_e8710_ == 0u);
                                            }
                                            let _e8714_ = phi_17699_;
                                            let _e8717_ = bitcast<u32>(_e7092_.y);
                                            let _e8718_ = (_e8717_ & 2139095040u);
                                            if (_e8718_ == 2139095040u) {
                                                phi_17715_ = true;
                                            } else {
                                                phi_17715_ = (_e8718_ == 0u);
                                            }
                                            let _e8722_ = phi_17715_;
                                            let _e8725_ = bitcast<u32>(_e7092_.z);
                                            let _e8726_ = (_e8725_ & 2139095040u);
                                            if (_e8726_ == 2139095040u) {
                                                phi_17731_ = true;
                                            } else {
                                                phi_17731_ = (_e8726_ == 0u);
                                            }
                                            let _e8730_ = phi_17731_;
                                            let _e8733_ = bitcast<u32>(_e7092_.w);
                                            let _e8734_ = (_e8733_ & 2139095040u);
                                            if (_e8734_ == 2139095040u) {
                                                phi_17747_ = true;
                                            } else {
                                                phi_17747_ = (_e8734_ == 0u);
                                            }
                                            let _e8738_ = phi_17747_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e8709_, 0u, _e8714_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8717_, 0u, _e8722_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8725_, 0u, _e8730_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e8733_, 0u, _e8738_));
                                            workgroupBarrier();
                                            phi_17781_ = 128u;
                                            loop {
                                                let _e8742_ = phi_17781_;
                                                let _e8743_ = (_e8742_ > 0u);
                                                if _e8743_ {
                                                    if (_e7110_ < _e8742_) {
                                                        let _e8745_ = (_e7110_ + _e8742_);
                                                        if (_e8745_ < 1024u) {
                                                        } else {
                                                            phi_20471_ = true;
                                                            break;
                                                        }
                                                        let _e8748_ = scan_scratch[_e8745_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20471_ = true;
                                                            break;
                                                        }
                                                        let _e8749_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8749_ + _e8748_);
                                                        let _e8751_ = (256u + _e8745_);
                                                        if (_e8751_ < 1024u) {
                                                        } else {
                                                            phi_20471_ = true;
                                                            break;
                                                        }
                                                        let _e8754_ = scan_scratch[_e8751_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20471_ = true;
                                                            break;
                                                        }
                                                        let _e8755_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8755_ + _e8754_);
                                                        let _e8757_ = (512u + _e8745_);
                                                        if (_e8757_ < 1024u) {
                                                        } else {
                                                            phi_20471_ = true;
                                                            break;
                                                        }
                                                        let _e8760_ = scan_scratch[_e8757_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20471_ = true;
                                                            break;
                                                        }
                                                        let _e8761_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8761_ + _e8760_);
                                                        let _e8763_ = (768u + _e8745_);
                                                        if (_e8763_ < 1024u) {
                                                        } else {
                                                            phi_20471_ = true;
                                                            break;
                                                        }
                                                        let _e8766_ = scan_scratch[_e8763_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20471_ = true;
                                                            break;
                                                        }
                                                        let _e8767_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e8767_ + _e8766_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17782_ = (_e8742_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17782_ = u32();
                                                }
                                                let _e8772_ = phi_17782_;
                                                phi_17781_ = _e8772_;
                                                phi_20471_ = _e8663_;
                                                if !(_e8743_) {
                                                    break;
                                                }
                                            }
                                            let _e8775_ = phi_20471_;
                                            if _e8775_ {
                                                break;
                                            }
                                            let _e8776_ = scan_scratch[0];
                                            let _e8777_ = bitcast<u32>(_e8776_);
                                            let _e8778_ = (_e8777_ & 2139095040u);
                                            if (_e8778_ == 2139095040u) {
                                                phi_17882_ = true;
                                            } else {
                                                phi_17882_ = (_e8778_ == 0u);
                                            }
                                            let _e8782_ = phi_17882_;
                                            let _e8785_ = scan_scratch[256];
                                            let _e8786_ = bitcast<u32>(_e8785_);
                                            let _e8787_ = (_e8786_ & 2139095040u);
                                            if (_e8787_ == 2139095040u) {
                                                phi_17900_ = true;
                                            } else {
                                                phi_17900_ = (_e8787_ == 0u);
                                            }
                                            let _e8791_ = phi_17900_;
                                            let _e8794_ = scan_scratch[512];
                                            let _e8795_ = bitcast<u32>(_e8794_);
                                            let _e8796_ = (_e8795_ & 2139095040u);
                                            if (_e8796_ == 2139095040u) {
                                                phi_17918_ = true;
                                            } else {
                                                phi_17918_ = (_e8796_ == 0u);
                                            }
                                            let _e8800_ = phi_17918_;
                                            let _e8803_ = scan_scratch[768];
                                            let _e8804_ = bitcast<u32>(_e8803_);
                                            let _e8805_ = (_e8804_ & 2139095040u);
                                            if (_e8805_ == 2139095040u) {
                                                phi_17936_ = true;
                                            } else {
                                                phi_17936_ = (_e8805_ == 0u);
                                            }
                                            let _e8809_ = phi_17936_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e8813_ = (_e8704_ < _e104_);
                                                if _e8813_ {
                                                    if _e8813_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8704_] = vec4<f32>(bitcast<f32>(select(_e8777_, 0u, _e8782_)), bitcast<f32>(select(_e8786_, 0u, _e8791_)), bitcast<f32>(select(_e8795_, 0u, _e8800_)), bitcast<f32>(select(_e8804_, 0u, _e8809_)));
                                                }
                                            }
                                            let _e8816_ = (_e7097_ + 15u);
                                            let _e8821_ = bitcast<u32>(_e7090_.x);
                                            let _e8822_ = (_e8821_ & 2139095040u);
                                            if (_e8822_ == 2139095040u) {
                                                phi_17973_ = true;
                                            } else {
                                                phi_17973_ = (_e8822_ == 0u);
                                            }
                                            let _e8826_ = phi_17973_;
                                            let _e8829_ = bitcast<u32>(_e7090_.y);
                                            let _e8830_ = (_e8829_ & 2139095040u);
                                            if (_e8830_ == 2139095040u) {
                                                phi_17989_ = true;
                                            } else {
                                                phi_17989_ = (_e8830_ == 0u);
                                            }
                                            let _e8834_ = phi_17989_;
                                            let _e8837_ = bitcast<u32>(_e7090_.z);
                                            let _e8838_ = (_e8837_ & 2139095040u);
                                            if (_e8838_ == 2139095040u) {
                                                phi_18005_ = true;
                                            } else {
                                                phi_18005_ = (_e8838_ == 0u);
                                            }
                                            let _e8842_ = phi_18005_;
                                            let _e8845_ = bitcast<u32>(_e7090_.w);
                                            let _e8846_ = (_e8845_ & 2139095040u);
                                            if (_e8846_ == 2139095040u) {
                                                phi_18021_ = true;
                                            } else {
                                                phi_18021_ = (_e8846_ == 0u);
                                            }
                                            let _e8850_ = phi_18021_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e8821_, 0u, _e8826_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8829_, 0u, _e8834_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8837_, 0u, _e8842_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e8845_, 0u, _e8850_));
                                            workgroupBarrier();
                                            phi_18055_ = 128u;
                                            loop {
                                                let _e8854_ = phi_18055_;
                                                let _e8855_ = (_e8854_ > 0u);
                                                if _e8855_ {
                                                    if (_e7110_ < _e8854_) {
                                                        let _e8857_ = (_e7110_ + _e8854_);
                                                        if (_e8857_ < 1024u) {
                                                        } else {
                                                            phi_20493_ = true;
                                                            break;
                                                        }
                                                        let _e8860_ = scan_scratch[_e8857_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20493_ = true;
                                                            break;
                                                        }
                                                        let _e8861_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8861_ + _e8860_);
                                                        let _e8863_ = (256u + _e8857_);
                                                        if (_e8863_ < 1024u) {
                                                        } else {
                                                            phi_20493_ = true;
                                                            break;
                                                        }
                                                        let _e8866_ = scan_scratch[_e8863_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20493_ = true;
                                                            break;
                                                        }
                                                        let _e8867_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8867_ + _e8866_);
                                                        let _e8869_ = (512u + _e8857_);
                                                        if (_e8869_ < 1024u) {
                                                        } else {
                                                            phi_20493_ = true;
                                                            break;
                                                        }
                                                        let _e8872_ = scan_scratch[_e8869_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20493_ = true;
                                                            break;
                                                        }
                                                        let _e8873_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8873_ + _e8872_);
                                                        let _e8875_ = (768u + _e8857_);
                                                        if (_e8875_ < 1024u) {
                                                        } else {
                                                            phi_20493_ = true;
                                                            break;
                                                        }
                                                        let _e8878_ = scan_scratch[_e8875_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20493_ = true;
                                                            break;
                                                        }
                                                        let _e8879_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e8879_ + _e8878_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18056_ = (_e8854_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18056_ = u32();
                                                }
                                                let _e8884_ = phi_18056_;
                                                phi_18055_ = _e8884_;
                                                phi_20493_ = _e8775_;
                                                if !(_e8855_) {
                                                    break;
                                                }
                                            }
                                            let _e8887_ = phi_20493_;
                                            if _e8887_ {
                                                break;
                                            }
                                            let _e8888_ = scan_scratch[0];
                                            let _e8889_ = bitcast<u32>(_e8888_);
                                            let _e8890_ = (_e8889_ & 2139095040u);
                                            if (_e8890_ == 2139095040u) {
                                                phi_18156_ = true;
                                            } else {
                                                phi_18156_ = (_e8890_ == 0u);
                                            }
                                            let _e8894_ = phi_18156_;
                                            let _e8897_ = scan_scratch[256];
                                            let _e8898_ = bitcast<u32>(_e8897_);
                                            let _e8899_ = (_e8898_ & 2139095040u);
                                            if (_e8899_ == 2139095040u) {
                                                phi_18174_ = true;
                                            } else {
                                                phi_18174_ = (_e8899_ == 0u);
                                            }
                                            let _e8903_ = phi_18174_;
                                            let _e8906_ = scan_scratch[512];
                                            let _e8907_ = bitcast<u32>(_e8906_);
                                            let _e8908_ = (_e8907_ & 2139095040u);
                                            if (_e8908_ == 2139095040u) {
                                                phi_18192_ = true;
                                            } else {
                                                phi_18192_ = (_e8908_ == 0u);
                                            }
                                            let _e8912_ = phi_18192_;
                                            let _e8915_ = scan_scratch[768];
                                            let _e8916_ = bitcast<u32>(_e8915_);
                                            let _e8917_ = (_e8916_ & 2139095040u);
                                            if (_e8917_ == 2139095040u) {
                                                phi_18210_ = true;
                                            } else {
                                                phi_18210_ = (_e8917_ == 0u);
                                            }
                                            let _e8921_ = phi_18210_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e8925_ = (_e8816_ < _e104_);
                                                if _e8925_ {
                                                    if _e8925_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8816_] = vec4<f32>(bitcast<f32>(select(_e8889_, 0u, _e8894_)), bitcast<f32>(select(_e8898_, 0u, _e8903_)), bitcast<f32>(select(_e8907_, 0u, _e8912_)), bitcast<f32>(select(_e8916_, 0u, _e8921_)));
                                                }
                                            }
                                            let _e8928_ = (_e7097_ + 16u);
                                            let _e8933_ = bitcast<u32>(_e7088_.x);
                                            let _e8934_ = (_e8933_ & 2139095040u);
                                            if (_e8934_ == 2139095040u) {
                                                phi_18247_ = true;
                                            } else {
                                                phi_18247_ = (_e8934_ == 0u);
                                            }
                                            let _e8938_ = phi_18247_;
                                            let _e8941_ = bitcast<u32>(_e7088_.y);
                                            let _e8942_ = (_e8941_ & 2139095040u);
                                            if (_e8942_ == 2139095040u) {
                                                phi_18263_ = true;
                                            } else {
                                                phi_18263_ = (_e8942_ == 0u);
                                            }
                                            let _e8946_ = phi_18263_;
                                            let _e8949_ = bitcast<u32>(_e7088_.z);
                                            let _e8950_ = (_e8949_ & 2139095040u);
                                            if (_e8950_ == 2139095040u) {
                                                phi_18279_ = true;
                                            } else {
                                                phi_18279_ = (_e8950_ == 0u);
                                            }
                                            let _e8954_ = phi_18279_;
                                            let _e8957_ = bitcast<u32>(_e7088_.w);
                                            let _e8958_ = (_e8957_ & 2139095040u);
                                            if (_e8958_ == 2139095040u) {
                                                phi_18295_ = true;
                                            } else {
                                                phi_18295_ = (_e8958_ == 0u);
                                            }
                                            let _e8962_ = phi_18295_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e8933_, 0u, _e8938_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8941_, 0u, _e8946_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8949_, 0u, _e8954_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e8957_, 0u, _e8962_));
                                            workgroupBarrier();
                                            phi_18329_ = 128u;
                                            loop {
                                                let _e8966_ = phi_18329_;
                                                let _e8967_ = (_e8966_ > 0u);
                                                if _e8967_ {
                                                    if (_e7110_ < _e8966_) {
                                                        let _e8969_ = (_e7110_ + _e8966_);
                                                        if (_e8969_ < 1024u) {
                                                        } else {
                                                            phi_20515_ = true;
                                                            break;
                                                        }
                                                        let _e8972_ = scan_scratch[_e8969_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20515_ = true;
                                                            break;
                                                        }
                                                        let _e8973_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8973_ + _e8972_);
                                                        let _e8975_ = (256u + _e8969_);
                                                        if (_e8975_ < 1024u) {
                                                        } else {
                                                            phi_20515_ = true;
                                                            break;
                                                        }
                                                        let _e8978_ = scan_scratch[_e8975_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20515_ = true;
                                                            break;
                                                        }
                                                        let _e8979_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8979_ + _e8978_);
                                                        let _e8981_ = (512u + _e8969_);
                                                        if (_e8981_ < 1024u) {
                                                        } else {
                                                            phi_20515_ = true;
                                                            break;
                                                        }
                                                        let _e8984_ = scan_scratch[_e8981_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20515_ = true;
                                                            break;
                                                        }
                                                        let _e8985_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8985_ + _e8984_);
                                                        let _e8987_ = (768u + _e8969_);
                                                        if (_e8987_ < 1024u) {
                                                        } else {
                                                            phi_20515_ = true;
                                                            break;
                                                        }
                                                        let _e8990_ = scan_scratch[_e8987_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20515_ = true;
                                                            break;
                                                        }
                                                        let _e8991_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e8991_ + _e8990_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18330_ = (_e8966_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18330_ = u32();
                                                }
                                                let _e8996_ = phi_18330_;
                                                phi_18329_ = _e8996_;
                                                phi_20515_ = _e8887_;
                                                if !(_e8967_) {
                                                    break;
                                                }
                                            }
                                            let _e8999_ = phi_20515_;
                                            if _e8999_ {
                                                break;
                                            }
                                            let _e9000_ = scan_scratch[0];
                                            let _e9001_ = bitcast<u32>(_e9000_);
                                            let _e9002_ = (_e9001_ & 2139095040u);
                                            if (_e9002_ == 2139095040u) {
                                                phi_18430_ = true;
                                            } else {
                                                phi_18430_ = (_e9002_ == 0u);
                                            }
                                            let _e9006_ = phi_18430_;
                                            let _e9009_ = scan_scratch[256];
                                            let _e9010_ = bitcast<u32>(_e9009_);
                                            let _e9011_ = (_e9010_ & 2139095040u);
                                            if (_e9011_ == 2139095040u) {
                                                phi_18448_ = true;
                                            } else {
                                                phi_18448_ = (_e9011_ == 0u);
                                            }
                                            let _e9015_ = phi_18448_;
                                            let _e9018_ = scan_scratch[512];
                                            let _e9019_ = bitcast<u32>(_e9018_);
                                            let _e9020_ = (_e9019_ & 2139095040u);
                                            if (_e9020_ == 2139095040u) {
                                                phi_18466_ = true;
                                            } else {
                                                phi_18466_ = (_e9020_ == 0u);
                                            }
                                            let _e9024_ = phi_18466_;
                                            let _e9027_ = scan_scratch[768];
                                            let _e9028_ = bitcast<u32>(_e9027_);
                                            let _e9029_ = (_e9028_ & 2139095040u);
                                            if (_e9029_ == 2139095040u) {
                                                phi_18484_ = true;
                                            } else {
                                                phi_18484_ = (_e9029_ == 0u);
                                            }
                                            let _e9033_ = phi_18484_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e9037_ = (_e8928_ < _e104_);
                                                if _e9037_ {
                                                    if _e9037_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8928_] = vec4<f32>(bitcast<f32>(select(_e9001_, 0u, _e9006_)), bitcast<f32>(select(_e9010_, 0u, _e9015_)), bitcast<f32>(select(_e9019_, 0u, _e9024_)), bitcast<f32>(select(_e9028_, 0u, _e9033_)));
                                                }
                                            }
                                            let _e9040_ = (_e7097_ + 17u);
                                            let _e9045_ = bitcast<u32>(_e7086_.x);
                                            let _e9046_ = (_e9045_ & 2139095040u);
                                            if (_e9046_ == 2139095040u) {
                                                phi_18521_ = true;
                                            } else {
                                                phi_18521_ = (_e9046_ == 0u);
                                            }
                                            let _e9050_ = phi_18521_;
                                            let _e9053_ = bitcast<u32>(_e7086_.y);
                                            let _e9054_ = (_e9053_ & 2139095040u);
                                            if (_e9054_ == 2139095040u) {
                                                phi_18537_ = true;
                                            } else {
                                                phi_18537_ = (_e9054_ == 0u);
                                            }
                                            let _e9058_ = phi_18537_;
                                            let _e9061_ = bitcast<u32>(_e7086_.z);
                                            let _e9062_ = (_e9061_ & 2139095040u);
                                            if (_e9062_ == 2139095040u) {
                                                phi_18553_ = true;
                                            } else {
                                                phi_18553_ = (_e9062_ == 0u);
                                            }
                                            let _e9066_ = phi_18553_;
                                            let _e9069_ = bitcast<u32>(_e7086_.w);
                                            let _e9070_ = (_e9069_ & 2139095040u);
                                            if (_e9070_ == 2139095040u) {
                                                phi_18569_ = true;
                                            } else {
                                                phi_18569_ = (_e9070_ == 0u);
                                            }
                                            let _e9074_ = phi_18569_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e9045_, 0u, _e9050_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e9053_, 0u, _e9058_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e9061_, 0u, _e9066_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e9069_, 0u, _e9074_));
                                            workgroupBarrier();
                                            phi_18603_ = 128u;
                                            loop {
                                                let _e9078_ = phi_18603_;
                                                let _e9079_ = (_e9078_ > 0u);
                                                if _e9079_ {
                                                    if (_e7110_ < _e9078_) {
                                                        let _e9081_ = (_e7110_ + _e9078_);
                                                        if (_e9081_ < 1024u) {
                                                        } else {
                                                            phi_20537_ = true;
                                                            break;
                                                        }
                                                        let _e9084_ = scan_scratch[_e9081_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20537_ = true;
                                                            break;
                                                        }
                                                        let _e9085_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e9085_ + _e9084_);
                                                        let _e9087_ = (256u + _e9081_);
                                                        if (_e9087_ < 1024u) {
                                                        } else {
                                                            phi_20537_ = true;
                                                            break;
                                                        }
                                                        let _e9090_ = scan_scratch[_e9087_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20537_ = true;
                                                            break;
                                                        }
                                                        let _e9091_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e9091_ + _e9090_);
                                                        let _e9093_ = (512u + _e9081_);
                                                        if (_e9093_ < 1024u) {
                                                        } else {
                                                            phi_20537_ = true;
                                                            break;
                                                        }
                                                        let _e9096_ = scan_scratch[_e9093_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20537_ = true;
                                                            break;
                                                        }
                                                        let _e9097_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e9097_ + _e9096_);
                                                        let _e9099_ = (768u + _e9081_);
                                                        if (_e9099_ < 1024u) {
                                                        } else {
                                                            phi_20537_ = true;
                                                            break;
                                                        }
                                                        let _e9102_ = scan_scratch[_e9099_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20537_ = true;
                                                            break;
                                                        }
                                                        let _e9103_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e9103_ + _e9102_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18604_ = (_e9078_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18604_ = u32();
                                                }
                                                let _e9108_ = phi_18604_;
                                                phi_18603_ = _e9108_;
                                                phi_20537_ = _e8999_;
                                                if !(_e9079_) {
                                                    break;
                                                }
                                            }
                                            let _e9111_ = phi_20537_;
                                            if _e9111_ {
                                                break;
                                            }
                                            let _e9112_ = scan_scratch[0];
                                            let _e9113_ = bitcast<u32>(_e9112_);
                                            let _e9114_ = (_e9113_ & 2139095040u);
                                            if (_e9114_ == 2139095040u) {
                                                phi_18704_ = true;
                                            } else {
                                                phi_18704_ = (_e9114_ == 0u);
                                            }
                                            let _e9118_ = phi_18704_;
                                            let _e9121_ = scan_scratch[256];
                                            let _e9122_ = bitcast<u32>(_e9121_);
                                            let _e9123_ = (_e9122_ & 2139095040u);
                                            if (_e9123_ == 2139095040u) {
                                                phi_18722_ = true;
                                            } else {
                                                phi_18722_ = (_e9123_ == 0u);
                                            }
                                            let _e9127_ = phi_18722_;
                                            let _e9130_ = scan_scratch[512];
                                            let _e9131_ = bitcast<u32>(_e9130_);
                                            let _e9132_ = (_e9131_ & 2139095040u);
                                            if (_e9132_ == 2139095040u) {
                                                phi_18740_ = true;
                                            } else {
                                                phi_18740_ = (_e9132_ == 0u);
                                            }
                                            let _e9136_ = phi_18740_;
                                            let _e9139_ = scan_scratch[768];
                                            let _e9140_ = bitcast<u32>(_e9139_);
                                            let _e9141_ = (_e9140_ & 2139095040u);
                                            if (_e9141_ == 2139095040u) {
                                                phi_18758_ = true;
                                            } else {
                                                phi_18758_ = (_e9141_ == 0u);
                                            }
                                            let _e9145_ = phi_18758_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e9149_ = (_e9040_ < _e104_);
                                                if _e9149_ {
                                                    if _e9149_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e9040_] = vec4<f32>(bitcast<f32>(select(_e9113_, 0u, _e9118_)), bitcast<f32>(select(_e9122_, 0u, _e9127_)), bitcast<f32>(select(_e9131_, 0u, _e9136_)), bitcast<f32>(select(_e9140_, 0u, _e9145_)));
                                                }
                                            }
                                            let _e9152_ = (_e7097_ + 18u);
                                            let _e9157_ = bitcast<u32>(_e7084_.x);
                                            let _e9158_ = (_e9157_ & 2139095040u);
                                            if (_e9158_ == 2139095040u) {
                                                phi_18795_ = true;
                                            } else {
                                                phi_18795_ = (_e9158_ == 0u);
                                            }
                                            let _e9162_ = phi_18795_;
                                            let _e9165_ = bitcast<u32>(_e7084_.y);
                                            let _e9166_ = (_e9165_ & 2139095040u);
                                            if (_e9166_ == 2139095040u) {
                                                phi_18811_ = true;
                                            } else {
                                                phi_18811_ = (_e9166_ == 0u);
                                            }
                                            let _e9170_ = phi_18811_;
                                            let _e9173_ = bitcast<u32>(_e7084_.z);
                                            let _e9174_ = (_e9173_ & 2139095040u);
                                            if (_e9174_ == 2139095040u) {
                                                phi_18827_ = true;
                                            } else {
                                                phi_18827_ = (_e9174_ == 0u);
                                            }
                                            let _e9178_ = phi_18827_;
                                            let _e9181_ = bitcast<u32>(_e7084_.w);
                                            let _e9182_ = (_e9181_ & 2139095040u);
                                            if (_e9182_ == 2139095040u) {
                                                phi_18843_ = true;
                                            } else {
                                                phi_18843_ = (_e9182_ == 0u);
                                            }
                                            let _e9186_ = phi_18843_;
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = bitcast<f32>(select(_e9157_, 0u, _e9162_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e9165_, 0u, _e9170_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e9173_, 0u, _e9178_));
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7151_] = bitcast<f32>(select(_e9181_, 0u, _e9186_));
                                            workgroupBarrier();
                                            phi_18877_ = 128u;
                                            loop {
                                                let _e9190_ = phi_18877_;
                                                let _e9191_ = (_e9190_ > 0u);
                                                if _e9191_ {
                                                    if (_e7110_ < _e9190_) {
                                                        let _e9193_ = (_e7110_ + _e9190_);
                                                        if (_e9193_ < 1024u) {
                                                        } else {
                                                            phi_20559_ = true;
                                                            break;
                                                        }
                                                        let _e9196_ = scan_scratch[_e9193_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20559_ = true;
                                                            break;
                                                        }
                                                        let _e9197_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e9197_ + _e9196_);
                                                        let _e9199_ = (256u + _e9193_);
                                                        if (_e9199_ < 1024u) {
                                                        } else {
                                                            phi_20559_ = true;
                                                            break;
                                                        }
                                                        let _e9202_ = scan_scratch[_e9199_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20559_ = true;
                                                            break;
                                                        }
                                                        let _e9203_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e9203_ + _e9202_);
                                                        let _e9205_ = (512u + _e9193_);
                                                        if (_e9205_ < 1024u) {
                                                        } else {
                                                            phi_20559_ = true;
                                                            break;
                                                        }
                                                        let _e9208_ = scan_scratch[_e9205_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20559_ = true;
                                                            break;
                                                        }
                                                        let _e9209_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e9209_ + _e9208_);
                                                        let _e9211_ = (768u + _e9193_);
                                                        if (_e9211_ < 1024u) {
                                                        } else {
                                                            phi_20559_ = true;
                                                            break;
                                                        }
                                                        let _e9214_ = scan_scratch[_e9211_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20559_ = true;
                                                            break;
                                                        }
                                                        let _e9215_ = scan_scratch[_e7151_];
                                                        scan_scratch[_e7151_] = (_e9215_ + _e9214_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18878_ = (_e9190_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18878_ = u32();
                                                }
                                                let _e9220_ = phi_18878_;
                                                phi_18877_ = _e9220_;
                                                phi_20559_ = _e9111_;
                                                if !(_e9191_) {
                                                    break;
                                                }
                                            }
                                            let _e9223_ = phi_20559_;
                                            if _e9223_ {
                                                break;
                                            }
                                            let _e9224_ = scan_scratch[0];
                                            let _e9225_ = bitcast<u32>(_e9224_);
                                            let _e9226_ = (_e9225_ & 2139095040u);
                                            if (_e9226_ == 2139095040u) {
                                                phi_18978_ = true;
                                            } else {
                                                phi_18978_ = (_e9226_ == 0u);
                                            }
                                            let _e9230_ = phi_18978_;
                                            let _e9233_ = scan_scratch[256];
                                            let _e9234_ = bitcast<u32>(_e9233_);
                                            let _e9235_ = (_e9234_ & 2139095040u);
                                            if (_e9235_ == 2139095040u) {
                                                phi_18996_ = true;
                                            } else {
                                                phi_18996_ = (_e9235_ == 0u);
                                            }
                                            let _e9239_ = phi_18996_;
                                            let _e9242_ = scan_scratch[512];
                                            let _e9243_ = bitcast<u32>(_e9242_);
                                            let _e9244_ = (_e9243_ & 2139095040u);
                                            if (_e9244_ == 2139095040u) {
                                                phi_19014_ = true;
                                            } else {
                                                phi_19014_ = (_e9244_ == 0u);
                                            }
                                            let _e9248_ = phi_19014_;
                                            let _e9251_ = scan_scratch[768];
                                            let _e9252_ = bitcast<u32>(_e9251_);
                                            let _e9253_ = (_e9252_ & 2139095040u);
                                            if (_e9253_ == 2139095040u) {
                                                phi_19032_ = true;
                                            } else {
                                                phi_19032_ = (_e9253_ == 0u);
                                            }
                                            let _e9257_ = phi_19032_;
                                            workgroupBarrier();
                                            if _e7229_ {
                                                let _e9261_ = (_e9152_ < _e104_);
                                                if _e9261_ {
                                                    if _e9261_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e9152_] = vec4<f32>(bitcast<f32>(select(_e9225_, 0u, _e9230_)), bitcast<f32>(select(_e9234_, 0u, _e9239_)), bitcast<f32>(select(_e9243_, 0u, _e9248_)), bitcast<f32>(select(_e9252_, 0u, _e9257_)));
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
fn strip_lm_adj_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    function_();
    return;
}

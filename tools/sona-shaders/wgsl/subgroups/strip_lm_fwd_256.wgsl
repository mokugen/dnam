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

struct type_23_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
}

struct type_27_ {
    member: vec4<f32>,
    member_1_: vec4<f32>,
}

var<private> wg_id_1_: vec3<u32>;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_14_;
@group(0) @binding(1) 
var<storage> inputs: type_6_;
@group(0) @binding(4) 
var<storage, read_write> tile_checkpoints: type_6_;
@group(0) @binding(2) 
var<storage> mod_inputs: type_6_;
@group(0) @binding(3) 
var<storage> stage_params: type_6_;
var<workgroup> scan_scratch: array<f32, 1024>;
@group(0) @binding(5) 
var<storage, read_write> outputs: type_6_;
@group(0) @binding(6) 
var<storage, read_write> aux_outputs: type_6_;

fn function_() {
    var local: array<vec4<f32>, 4>;
    var local_1_: array<vec4<f32>, 4>;
    var local_2_: array<vec4<f32>, 4>;
    var local_3_: array<vec4<f32>, 4>;
    var local_4_: array<type_23_, 4>;
    var phi_206_: vec4<f32>;
    var phi_219_: vec4<f32>;
    var phi_232_: vec4<f32>;
    var phi_245_: vec4<f32>;
    var phi_258_: vec4<f32>;
    var phi_271_: vec4<f32>;
    var phi_284_: vec4<f32>;
    var phi_297_: vec4<f32>;
    var phi_310_: vec4<f32>;
    var phi_323_: vec4<f32>;
    var phi_336_: vec4<f32>;
    var phi_349_: vec4<f32>;
    var phi_362_: vec4<f32>;
    var phi_376_: vec4<f32>;
    var phi_389_: vec4<f32>;
    var phi_402_: vec4<f32>;
    var phi_415_: vec4<f32>;
    var phi_428_: vec4<f32>;
    var phi_441_: vec4<f32>;
    var phi_5379_: u32;
    var phi_5397_: vec4<f32>;
    var phi_5410_: vec4<f32>;
    var phi_5426_: vec4<f32>;
    var phi_5427_: vec4<f32>;
    var phi_5443_: vec4<f32>;
    var phi_5444_: vec4<f32>;
    var phi_14232_: bool;
    var phi_5462_: u32;
    var phi_14231_: bool;
    var phi_5472_: u32;
    var phi_5515_: u32;
    var phi_5553_: vec4<f32>;
    var phi_5566_: vec4<f32>;
    var phi_5516_: u32;
    var phi_14224_: bool;
    var phi_5773_: f32;
    var phi_5784_: f32;
    var phi_5750_: f32;
    var phi_5761_: f32;
    var phi_5786_: array<f32, 2>;
    var phi_5911_: type_23_;
    var phi_5912_: type_23_;
    var phi_6018_: type_23_;
    var phi_6020_: u32;
    var phi_6023_: type_23_;
    var phi_6123_: type_23_;
    var phi_6125_: type_23_;
    var phi_6126_: bool;
    var phi_6130_: type_23_;
    var phi_6183_: type_23_;
    var phi_6021_: u32;
    var phi_6024_: type_23_;
    var phi_14266_: bool;
    var phi_6251_: array<f32, 2>;
    var phi_6274_: array<f32, 2>;
    var phi_6332_: u32;
    var phi_6333_: u32;
    var phi_6372_: bool;
    var phi_6389_: bool;
    var phi_6401_: u32;
    var phi_6404_: array<f32, 2>;
    var phi_6529_: bool;
    var phi_6561_: bool;
    var phi_6465_: bool;
    var phi_6497_: bool;
    var phi_6402_: u32;
    var phi_6405_: array<f32, 2>;
    var phi_14282_: bool;
    var phi_14310_: bool;
    var phi_5473_: u32;
    var phi_14309_: bool;
    var phi_14312_: bool;
    var phi_5463_: u32;
    var phi_14311_: bool;
    var phi_6581_: u32;
    var phi_6582_: u32;
    var phi_14313_: bool;
    var phi_14890_: bool;
    var phi_482_: u32;
    var phi_496_: u32;
    var phi_1020_: vec4<f32>;
    var phi_1032_: bool;
    var phi_1049_: bool;
    var phi_1066_: bool;
    var phi_1083_: bool;
    var phi_1105_: vec4<f32>;
    var phi_1117_: bool;
    var phi_1134_: bool;
    var phi_1151_: bool;
    var phi_1168_: bool;
    var phi_1175_: vec4<f32>;
    var phi_520_: vec4<f32>;
    var phi_536_: vec4<f32>;
    var phi_537_: vec4<f32>;
    var phi_701_: bool;
    var phi_718_: bool;
    var phi_735_: bool;
    var phi_752_: bool;
    var phi_769_: bool;
    var phi_786_: bool;
    var phi_882_: bool;
    var phi_898_: bool;
    var phi_914_: bool;
    var phi_930_: bool;
    var phi_951_: bool;
    var phi_967_: bool;
    var phi_983_: bool;
    var phi_999_: bool;
    var phi_552_: bool;
    var phi_569_: bool;
    var phi_586_: bool;
    var phi_634_: bool;
    var phi_650_: bool;
    var phi_666_: bool;
    var phi_682_: bool;
    var phi_1007_: type_27_;
    var phi_1177_: type_27_;
    var phi_1179_: type_27_;
    var phi_1228_: vec4<f32>;
    var phi_1241_: vec4<f32>;
    var phi_1254_: vec4<f32>;
    var phi_1267_: vec4<f32>;
    var phi_1203_: vec4<f32>;
    var phi_1216_: vec4<f32>;
    var phi_1268_: vec4<f32>;
    var phi_1269_: vec4<f32>;
    var phi_1270_: vec4<f32>;
    var phi_1271_: vec4<f32>;
    var phi_1272_: vec4<f32>;
    var phi_1273_: vec4<f32>;
    var phi_1274_: vec4<f32>;
    var phi_1275_: vec4<f32>;
    var phi_1277_: vec4<f32>;
    var phi_1278_: vec4<f32>;
    var phi_1279_: vec4<f32>;
    var phi_1280_: vec4<f32>;
    var phi_1281_: bool;
    var phi_14392_: bool;
    var phi_1290_: u32;
    var phi_1309_: f32;
    var phi_1426_: bool;
    var phi_1432_: f32;
    var phi_1433_: f32;
    var phi_1374_: f32;
    var phi_1375_: f32;
    var phi_1434_: f32;
    var phi_1445_: f32;
    var phi_1562_: bool;
    var phi_1568_: f32;
    var phi_1569_: f32;
    var phi_1510_: f32;
    var phi_1511_: f32;
    var phi_1570_: f32;
    var phi_1581_: f32;
    var phi_1699_: bool;
    var phi_1705_: f32;
    var phi_1706_: f32;
    var phi_1647_: f32;
    var phi_1648_: f32;
    var phi_1707_: f32;
    var phi_1718_: f32;
    var phi_1836_: bool;
    var phi_1842_: f32;
    var phi_1843_: f32;
    var phi_1784_: f32;
    var phi_1785_: f32;
    var phi_1844_: f32;
    var phi_1855_: f32;
    var phi_1972_: bool;
    var phi_1978_: f32;
    var phi_1979_: f32;
    var phi_1920_: f32;
    var phi_1921_: f32;
    var phi_1980_: f32;
    var phi_1994_: f32;
    var phi_2005_: bool;
    var phi_2011_: f32;
    var phi_2028_: f32;
    var phi_2039_: bool;
    var phi_2045_: f32;
    var phi_2046_: f32;
    var phi_2064_: bool;
    var phi_2066_: bool;
    var phi_2067_: bool;
    var phi_2085_: f32;
    var phi_2096_: f32;
    var phi_2214_: bool;
    var phi_2220_: f32;
    var phi_2221_: f32;
    var phi_2162_: f32;
    var phi_2163_: f32;
    var phi_2222_: f32;
    var phi_2340_: bool;
    var phi_2346_: f32;
    var phi_2347_: f32;
    var phi_2288_: f32;
    var phi_2289_: f32;
    var phi_2348_: f32;
    var phi_2507_: bool;
    var phi_2513_: f32;
    var phi_2514_: f32;
    var phi_2455_: f32;
    var phi_2456_: f32;
    var phi_2515_: f32;
    var phi_2643_: bool;
    var phi_2649_: f32;
    var phi_2650_: f32;
    var phi_2591_: f32;
    var phi_2592_: f32;
    var phi_2651_: f32;
    var phi_2681_: type_23_;
    var phi_2827_: type_23_;
    var phi_2828_: type_23_;
    var phi_2934_: type_23_;
    var phi_2936_: u32;
    var phi_2939_: type_23_;
    var phi_3039_: type_23_;
    var phi_3041_: type_23_;
    var phi_3042_: bool;
    var phi_3046_: type_23_;
    var phi_3099_: type_23_;
    var phi_2937_: u32;
    var phi_2940_: type_23_;
    var phi_14324_: bool;
    var phi_3163_: array<f32, 2>;
    var phi_3186_: array<f32, 2>;
    var phi_3244_: u32;
    var phi_3245_: u32;
    var phi_3288_: bool;
    var phi_3305_: bool;
    var phi_3330_: f32;
    var phi_3341_: f32;
    var phi_3459_: bool;
    var phi_3465_: f32;
    var phi_3466_: f32;
    var phi_3407_: f32;
    var phi_3408_: f32;
    var phi_3467_: f32;
    var phi_3585_: bool;
    var phi_3591_: f32;
    var phi_3592_: f32;
    var phi_3533_: f32;
    var phi_3534_: f32;
    var phi_3593_: f32;
    var phi_3752_: bool;
    var phi_3758_: f32;
    var phi_3759_: f32;
    var phi_3700_: f32;
    var phi_3701_: f32;
    var phi_3760_: f32;
    var phi_3888_: bool;
    var phi_3894_: f32;
    var phi_3895_: f32;
    var phi_3836_: f32;
    var phi_3837_: f32;
    var phi_3896_: f32;
    var phi_3926_: type_23_;
    var phi_4072_: type_23_;
    var phi_4073_: type_23_;
    var phi_4179_: type_23_;
    var phi_4181_: u32;
    var phi_4184_: type_23_;
    var phi_4284_: type_23_;
    var phi_4286_: type_23_;
    var phi_4287_: bool;
    var phi_4291_: type_23_;
    var phi_4344_: type_23_;
    var phi_4182_: u32;
    var phi_4185_: type_23_;
    var phi_14597_: bool;
    var phi_4408_: array<f32, 2>;
    var phi_4431_: array<f32, 2>;
    var phi_4490_: u32;
    var phi_4491_: u32;
    var phi_4534_: bool;
    var phi_4551_: bool;
    var phi_14709_: bool;
    var phi_4562_: type_23_;
    var phi_14708_: bool;
    var phi_4569_: f32;
    var phi_4570_: f32;
    var phi_4571_: f32;
    var phi_4572_: f32;
    var phi_4573_: f32;
    var phi_4574_: f32;
    var phi_4575_: f32;
    var phi_4576_: f32;
    var phi_4577_: f32;
    var phi_4578_: f32;
    var phi_4579_: f32;
    var phi_4580_: f32;
    var phi_14707_: bool;
    var phi_4581_: f32;
    var phi_4582_: f32;
    var phi_4583_: f32;
    var phi_4584_: f32;
    var phi_4585_: f32;
    var phi_4586_: f32;
    var phi_4587_: f32;
    var phi_4588_: f32;
    var phi_4589_: f32;
    var phi_4590_: f32;
    var phi_4591_: f32;
    var phi_4592_: f32;
    var phi_4593_: bool;
    var phi_4620_: f32;
    var phi_4623_: f32;
    var phi_4625_: f32;
    var phi_4627_: f32;
    var phi_4629_: u32;
    var phi_4631_: f32;
    var phi_4633_: f32;
    var phi_4635_: f32;
    var phi_4637_: f32;
    var phi_4662_: f32;
    var phi_4663_: f32;
    var phi_4664_: f32;
    var phi_4665_: f32;
    var phi_4683_: f32;
    var phi_4684_: f32;
    var phi_4685_: f32;
    var phi_4686_: f32;
    var phi_4621_: f32;
    var phi_4624_: f32;
    var phi_4626_: f32;
    var phi_4628_: f32;
    var phi_4630_: u32;
    var phi_4632_: f32;
    var phi_4634_: f32;
    var phi_4636_: f32;
    var phi_4638_: f32;
    var phi_4915_: f32;
    var phi_4920_: f32;
    var phi_4925_: f32;
    var phi_4930_: f32;
    var phi_4991_: f32;
    var phi_4994_: f32;
    var phi_4996_: f32;
    var phi_4998_: f32;
    var phi_5000_: u32;
    var phi_5002_: f32;
    var phi_5004_: f32;
    var phi_5006_: f32;
    var phi_5008_: f32;
    var phi_5069_: f32;
    var phi_5070_: f32;
    var phi_5071_: f32;
    var phi_5072_: f32;
    var phi_4992_: f32;
    var phi_4995_: f32;
    var phi_4997_: f32;
    var phi_4999_: f32;
    var phi_5001_: u32;
    var phi_5003_: f32;
    var phi_5005_: f32;
    var phi_5007_: f32;
    var phi_5009_: f32;
    var phi_14693_: bool;
    var phi_5159_: u32;
    var phi_5177_: bool;
    var phi_5201_: bool;
    var phi_5226_: bool;
    var phi_5250_: bool;
    var phi_5257_: array<f32, 2>;
    var phi_5258_: array<f32, 2>;
    var phi_4702_: f32;
    var phi_4707_: f32;
    var phi_4742_: f32;
    var phi_4745_: f32;
    var phi_4747_: f32;
    var phi_4749_: f32;
    var phi_4751_: u32;
    var phi_4753_: f32;
    var phi_4755_: f32;
    var phi_4792_: f32;
    var phi_4793_: f32;
    var phi_4743_: f32;
    var phi_4746_: f32;
    var phi_4748_: f32;
    var phi_4750_: f32;
    var phi_4752_: u32;
    var phi_4754_: f32;
    var phi_4756_: f32;
    var phi_14721_: bool;
    var phi_4850_: u32;
    var phi_4868_: bool;
    var phi_4892_: bool;
    var phi_4899_: array<f32, 2>;
    var phi_14737_: bool;
    var phi_5263_: f32;
    var phi_5264_: f32;
    var phi_5265_: f32;
    var phi_5266_: f32;
    var local_5_: f32;
    var local_6_: f32;
    var local_7_: f32;
    var local_8_: f32;
    var phi_14736_: bool;
    var phi_5271_: f32;
    var phi_5272_: f32;
    var phi_5273_: f32;
    var phi_5274_: f32;
    var phi_5275_: f32;
    var phi_5276_: f32;
    var phi_5277_: f32;
    var phi_5278_: f32;
    var phi_5279_: f32;
    var phi_5280_: f32;
    var phi_5281_: f32;
    var phi_5282_: f32;
    var phi_14730_: bool;
    var phi_1291_: u32;
    var phi_14729_: bool;
    var phi_14889_: bool;
    var phi_14888_: bool;
    var phi_6696_: bool;
    var phi_14886_: bool;
    var phi_6701_: bool;
    var phi_6717_: u32;
    var phi_6746_: vec4<f32>;
    var phi_6759_: vec4<f32>;
    var phi_6772_: vec4<f32>;
    var phi_6785_: vec4<f32>;
    var phi_14879_: bool;
    var phi_6787_: vec4<f32>;
    var phi_6790_: vec4<f32>;
    var phi_6792_: vec4<f32>;
    var phi_6794_: vec4<f32>;
    var phi_6796_: u32;
    var phi_6817_: u32;
    var phi_6839_: bool;
    var phi_6856_: bool;
    var phi_6873_: bool;
    var phi_6890_: bool;
    var phi_6919_: bool;
    var phi_6936_: bool;
    var phi_6953_: bool;
    var phi_6970_: bool;
    var phi_7024_: bool;
    var phi_7041_: bool;
    var phi_7058_: bool;
    var phi_7075_: bool;
    var phi_7104_: bool;
    var phi_7121_: bool;
    var phi_7138_: bool;
    var phi_7155_: bool;
    var phi_7695_: vec4<f32>;
    var phi_7707_: bool;
    var phi_7724_: bool;
    var phi_7741_: bool;
    var phi_7758_: bool;
    var phi_7780_: vec4<f32>;
    var phi_7792_: bool;
    var phi_7809_: bool;
    var phi_7826_: bool;
    var phi_7843_: bool;
    var phi_7850_: vec4<f32>;
    var phi_7195_: vec4<f32>;
    var phi_7211_: vec4<f32>;
    var phi_7212_: vec4<f32>;
    var phi_7376_: bool;
    var phi_7393_: bool;
    var phi_7410_: bool;
    var phi_7427_: bool;
    var phi_7444_: bool;
    var phi_7461_: bool;
    var phi_7557_: bool;
    var phi_7573_: bool;
    var phi_7589_: bool;
    var phi_7605_: bool;
    var phi_7626_: bool;
    var phi_7642_: bool;
    var phi_7658_: bool;
    var phi_7674_: bool;
    var phi_7227_: bool;
    var phi_7244_: bool;
    var phi_7261_: bool;
    var phi_7309_: bool;
    var phi_7325_: bool;
    var phi_7341_: bool;
    var phi_7357_: bool;
    var phi_7682_: type_27_;
    var phi_7852_: type_27_;
    var phi_7854_: type_27_;
    var phi_7903_: vec4<f32>;
    var phi_7916_: vec4<f32>;
    var phi_7929_: vec4<f32>;
    var phi_7942_: vec4<f32>;
    var phi_7878_: vec4<f32>;
    var phi_7891_: vec4<f32>;
    var phi_7943_: vec4<f32>;
    var phi_7944_: vec4<f32>;
    var phi_7945_: vec4<f32>;
    var phi_7946_: vec4<f32>;
    var phi_7947_: vec4<f32>;
    var phi_7948_: vec4<f32>;
    var phi_7949_: vec4<f32>;
    var phi_7950_: vec4<f32>;
    var phi_7952_: vec4<f32>;
    var phi_7953_: vec4<f32>;
    var phi_7954_: vec4<f32>;
    var phi_7955_: vec4<f32>;
    var phi_7956_: bool;
    var phi_14829_: bool;
    var phi_7965_: vec4<f32>;
    var phi_7968_: vec4<f32>;
    var phi_7970_: vec4<f32>;
    var phi_7972_: vec4<f32>;
    var phi_7974_: vec4<f32>;
    var phi_7976_: vec4<f32>;
    var phi_7978_: vec4<f32>;
    var phi_7980_: vec4<f32>;
    var phi_7982_: vec4<f32>;
    var phi_7984_: vec4<f32>;
    var phi_7986_: u32;
    var phi_8004_: f32;
    var phi_8121_: bool;
    var phi_8127_: f32;
    var phi_8128_: f32;
    var phi_8069_: f32;
    var phi_8070_: f32;
    var phi_8129_: f32;
    var phi_8140_: f32;
    var phi_8257_: bool;
    var phi_8263_: f32;
    var phi_8264_: f32;
    var phi_8205_: f32;
    var phi_8206_: f32;
    var phi_8265_: f32;
    var phi_8276_: f32;
    var phi_8394_: bool;
    var phi_8400_: f32;
    var phi_8401_: f32;
    var phi_8342_: f32;
    var phi_8343_: f32;
    var phi_8402_: f32;
    var phi_8413_: f32;
    var phi_8531_: bool;
    var phi_8537_: f32;
    var phi_8538_: f32;
    var phi_8479_: f32;
    var phi_8480_: f32;
    var phi_8539_: f32;
    var phi_8550_: f32;
    var phi_8667_: bool;
    var phi_8673_: f32;
    var phi_8674_: f32;
    var phi_8615_: f32;
    var phi_8616_: f32;
    var phi_8675_: f32;
    var phi_8689_: f32;
    var phi_8700_: bool;
    var phi_8706_: f32;
    var phi_8723_: f32;
    var phi_8734_: bool;
    var phi_8740_: f32;
    var phi_8741_: f32;
    var phi_8759_: bool;
    var phi_8761_: bool;
    var phi_8762_: bool;
    var phi_8780_: f32;
    var phi_8791_: f32;
    var phi_8909_: bool;
    var phi_8915_: f32;
    var phi_8916_: f32;
    var phi_8857_: f32;
    var phi_8858_: f32;
    var phi_8917_: f32;
    var phi_9035_: bool;
    var phi_9041_: f32;
    var phi_9042_: f32;
    var phi_8983_: f32;
    var phi_8984_: f32;
    var phi_9043_: f32;
    var phi_9202_: bool;
    var phi_9208_: f32;
    var phi_9209_: f32;
    var phi_9150_: f32;
    var phi_9151_: f32;
    var phi_9210_: f32;
    var phi_9338_: bool;
    var phi_9344_: f32;
    var phi_9345_: f32;
    var phi_9286_: f32;
    var phi_9287_: f32;
    var phi_9346_: f32;
    var phi_9376_: type_23_;
    var phi_9387_: f32;
    var phi_9398_: f32;
    var phi_9544_: type_23_;
    var phi_9545_: type_23_;
    var phi_9651_: type_23_;
    var phi_9653_: u32;
    var phi_9656_: type_23_;
    var phi_9756_: type_23_;
    var phi_9758_: type_23_;
    var phi_9759_: bool;
    var phi_9763_: type_23_;
    var phi_9816_: type_23_;
    var phi_9654_: u32;
    var phi_9657_: type_23_;
    var phi_14759_: bool;
    var phi_9880_: array<f32, 2>;
    var phi_9903_: array<f32, 2>;
    var phi_9961_: u32;
    var phi_9962_: u32;
    var phi_10005_: bool;
    var phi_10022_: bool;
    var phi_10043_: vec4<f32>;
    var phi_10054_: vec4<f32>;
    var phi_10083_: bool;
    var phi_10099_: vec4<f32>;
    var phi_10110_: bool;
    var phi_10126_: vec4<f32>;
    var phi_10137_: bool;
    var phi_10153_: vec4<f32>;
    var phi_10154_: vec4<f32>;
    var phi_10155_: vec4<f32>;
    var phi_10156_: vec4<f32>;
    var phi_10170_: f32;
    var phi_10181_: f32;
    var phi_10299_: bool;
    var phi_10305_: f32;
    var phi_10306_: f32;
    var phi_10247_: f32;
    var phi_10248_: f32;
    var phi_10307_: f32;
    var phi_10425_: bool;
    var phi_10431_: f32;
    var phi_10432_: f32;
    var phi_10373_: f32;
    var phi_10374_: f32;
    var phi_10433_: f32;
    var phi_10592_: bool;
    var phi_10598_: f32;
    var phi_10599_: f32;
    var phi_10540_: f32;
    var phi_10541_: f32;
    var phi_10600_: f32;
    var phi_10728_: bool;
    var phi_10734_: f32;
    var phi_10735_: f32;
    var phi_10676_: f32;
    var phi_10677_: f32;
    var phi_10736_: f32;
    var phi_10766_: type_23_;
    var phi_10777_: f32;
    var phi_10788_: f32;
    var phi_10934_: type_23_;
    var phi_10935_: type_23_;
    var phi_11041_: type_23_;
    var phi_11043_: u32;
    var phi_11046_: type_23_;
    var phi_11146_: type_23_;
    var phi_11148_: type_23_;
    var phi_11149_: bool;
    var phi_11153_: type_23_;
    var phi_11206_: type_23_;
    var phi_11044_: u32;
    var phi_11047_: type_23_;
    var phi_15083_: bool;
    var phi_11270_: array<f32, 2>;
    var phi_11293_: array<f32, 2>;
    var phi_11351_: u32;
    var phi_11352_: u32;
    var phi_11395_: bool;
    var phi_11412_: bool;
    var phi_11433_: vec4<f32>;
    var phi_11444_: vec4<f32>;
    var phi_11473_: bool;
    var phi_11489_: vec4<f32>;
    var phi_11500_: bool;
    var phi_11516_: vec4<f32>;
    var phi_11527_: bool;
    var phi_11543_: vec4<f32>;
    var phi_11544_: vec4<f32>;
    var phi_11545_: vec4<f32>;
    var phi_11546_: vec4<f32>;
    var phi_15209_: bool;
    var phi_11547_: vec4<f32>;
    var phi_11548_: vec4<f32>;
    var phi_11549_: vec4<f32>;
    var phi_11550_: vec4<f32>;
    var phi_11551_: vec4<f32>;
    var phi_15208_: bool;
    var phi_11552_: vec4<f32>;
    var phi_11553_: vec4<f32>;
    var phi_11554_: vec4<f32>;
    var phi_11555_: vec4<f32>;
    var phi_11556_: vec4<f32>;
    var phi_11557_: vec4<f32>;
    var phi_11558_: vec4<f32>;
    var phi_11559_: vec4<f32>;
    var phi_11560_: vec4<f32>;
    var phi_11561_: vec4<f32>;
    var phi_15207_: bool;
    var phi_11562_: vec4<f32>;
    var phi_11563_: vec4<f32>;
    var phi_11564_: vec4<f32>;
    var phi_11565_: vec4<f32>;
    var phi_11566_: vec4<f32>;
    var phi_11567_: vec4<f32>;
    var phi_11568_: vec4<f32>;
    var phi_11569_: vec4<f32>;
    var phi_11570_: vec4<f32>;
    var phi_11571_: vec4<f32>;
    var phi_11572_: bool;
    var phi_11965_: f32;
    var phi_11976_: f32;
    var phi_11988_: f32;
    var phi_11999_: f32;
    var phi_12012_: f32;
    var phi_12017_: f32;
    var phi_12022_: f32;
    var phi_12027_: f32;
    var phi_12052_: f32;
    var phi_12053_: f32;
    var phi_12054_: f32;
    var phi_12055_: f32;
    var phi_12056_: f32;
    var phi_12057_: f32;
    var phi_12058_: f32;
    var phi_12059_: f32;
    var phi_12088_: f32;
    var phi_12091_: f32;
    var phi_12093_: f32;
    var phi_12095_: f32;
    var phi_12097_: u32;
    var phi_12099_: f32;
    var phi_12101_: f32;
    var phi_12103_: f32;
    var phi_12105_: f32;
    var phi_12166_: f32;
    var phi_12167_: f32;
    var phi_12168_: f32;
    var phi_12169_: f32;
    var phi_12089_: f32;
    var phi_12092_: f32;
    var phi_12094_: f32;
    var phi_12096_: f32;
    var phi_12098_: u32;
    var phi_12100_: f32;
    var phi_12102_: f32;
    var phi_12104_: f32;
    var phi_12106_: f32;
    var phi_15193_: bool;
    var phi_12249_: array<f32, 2>;
    var phi_12250_: array<f32, 2>;
    var phi_12260_: u32;
    var phi_12278_: bool;
    var phi_12302_: bool;
    var phi_12327_: bool;
    var phi_12351_: bool;
    var phi_12358_: array<f32, 2>;
    var phi_12359_: array<f32, 2>;
    var phi_12371_: vec4<f32>;
    var phi_12383_: vec4<f32>;
    var phi_12395_: vec4<f32>;
    var phi_12407_: vec4<f32>;
    var phi_12436_: bool;
    var phi_12452_: vec4<f32>;
    var phi_12463_: bool;
    var phi_12479_: vec4<f32>;
    var phi_12490_: bool;
    var phi_12506_: vec4<f32>;
    var phi_12532_: bool;
    var phi_12548_: vec4<f32>;
    var phi_12559_: bool;
    var phi_12575_: vec4<f32>;
    var phi_12586_: bool;
    var phi_12602_: vec4<f32>;
    var phi_12603_: vec4<f32>;
    var phi_12604_: vec4<f32>;
    var phi_12605_: vec4<f32>;
    var phi_12606_: vec4<f32>;
    var phi_12607_: vec4<f32>;
    var phi_12608_: vec4<f32>;
    var phi_11605_: f32;
    var phi_11616_: f32;
    var phi_11629_: f32;
    var phi_11634_: f32;
    var phi_11651_: f32;
    var phi_11652_: f32;
    var phi_11653_: f32;
    var phi_11654_: f32;
    var phi_11669_: f32;
    var phi_11672_: f32;
    var phi_11674_: f32;
    var phi_11676_: f32;
    var phi_11678_: u32;
    var phi_11680_: f32;
    var phi_11682_: f32;
    var phi_11719_: f32;
    var phi_11720_: f32;
    var phi_11670_: f32;
    var phi_11673_: f32;
    var phi_11675_: f32;
    var phi_11677_: f32;
    var phi_11679_: u32;
    var phi_11681_: f32;
    var phi_11683_: f32;
    var phi_15233_: bool;
    var phi_11769_: array<f32, 2>;
    var phi_11779_: u32;
    var phi_11797_: bool;
    var phi_11821_: bool;
    var phi_11828_: array<f32, 2>;
    var phi_11840_: vec4<f32>;
    var phi_11852_: vec4<f32>;
    var phi_11881_: bool;
    var phi_11897_: vec4<f32>;
    var phi_11908_: bool;
    var phi_11924_: vec4<f32>;
    var phi_11935_: bool;
    var phi_11951_: vec4<f32>;
    var phi_11952_: vec4<f32>;
    var phi_11953_: vec4<f32>;
    var phi_11954_: vec4<f32>;
    var phi_15246_: bool;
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
    var phi_15245_: bool;
    var phi_12619_: vec4<f32>;
    var phi_12620_: vec4<f32>;
    var phi_12621_: vec4<f32>;
    var phi_12622_: vec4<f32>;
    var phi_12623_: vec4<f32>;
    var phi_12624_: vec4<f32>;
    var phi_12625_: vec4<f32>;
    var phi_12626_: vec4<f32>;
    var phi_12627_: vec4<f32>;
    var phi_12628_: vec4<f32>;
    var phi_15244_: bool;
    var phi_7966_: vec4<f32>;
    var phi_7969_: vec4<f32>;
    var phi_7971_: vec4<f32>;
    var phi_7973_: vec4<f32>;
    var phi_7975_: vec4<f32>;
    var phi_7977_: vec4<f32>;
    var phi_7979_: vec4<f32>;
    var phi_7981_: vec4<f32>;
    var phi_7983_: vec4<f32>;
    var phi_7985_: vec4<f32>;
    var phi_7987_: u32;
    var phi_15243_: bool;
    var local_9_: vec4<f32>;
    var local_10_: vec4<f32>;
    var local_11_: vec4<f32>;
    var local_12_: vec4<f32>;
    var local_13_: vec4<f32>;
    var local_14_: vec4<f32>;
    var local_15_: vec4<f32>;
    var local_16_: vec4<f32>;
    var phi_12760_: bool;
    var phi_12776_: bool;
    var phi_12792_: bool;
    var phi_12808_: bool;
    var local_17_: vec4<f32>;
    var local_18_: vec4<f32>;
    var local_19_: vec4<f32>;
    var local_20_: vec4<f32>;
    var local_21_: vec4<f32>;
    var local_22_: vec4<f32>;
    var local_23_: vec4<f32>;
    var local_24_: vec4<f32>;
    var phi_13055_: bool;
    var phi_13071_: bool;
    var phi_13087_: bool;
    var phi_13103_: bool;
    var phi_13119_: bool;
    var phi_13135_: bool;
    var phi_13151_: bool;
    var phi_13167_: bool;
    var phi_13227_: bool;
    var phi_13243_: bool;
    var phi_13259_: bool;
    var phi_13275_: bool;
    var phi_13292_: bool;
    var phi_13308_: bool;
    var phi_13324_: bool;
    var phi_13340_: bool;
    var phi_13400_: bool;
    var phi_13416_: bool;
    var phi_13432_: bool;
    var phi_13448_: bool;
    var phi_13571_: bool;
    var phi_13577_: f32;
    var phi_13578_: f32;
    var phi_13519_: f32;
    var phi_13520_: f32;
    var phi_13579_: f32;
    var phi_13615_: bool;
    var phi_13631_: bool;
    var phi_13647_: bool;
    var phi_13663_: bool;
    var phi_13692_: bool;
    var phi_13708_: bool;
    var phi_13724_: bool;
    var phi_13740_: bool;
    var phi_13748_: type_27_;
    var phi_12828_: bool;
    var phi_12844_: bool;
    var phi_12860_: bool;
    var phi_12876_: bool;
    var phi_12936_: bool;
    var phi_12952_: bool;
    var phi_12968_: bool;
    var phi_12984_: bool;
    var local_25_: vec4<f32>;
    var local_26_: vec4<f32>;
    var local_27_: vec4<f32>;
    var local_28_: vec4<f32>;
    var local_29_: vec4<f32>;
    var local_30_: vec4<f32>;
    var local_31_: vec4<f32>;
    var local_32_: vec4<f32>;
    var local_33_: vec4<f32>;
    var local_34_: vec4<f32>;
    var phi_15301_: bool;
    var phi_6788_: vec4<f32>;
    var phi_6791_: vec4<f32>;
    var phi_6793_: vec4<f32>;
    var phi_6795_: vec4<f32>;
    var phi_6797_: u32;
    var phi_15300_: bool;
    var local_35_: vec4<f32>;
    var phi_13843_: bool;
    var local_36_: vec4<f32>;
    var phi_13860_: bool;
    var local_37_: vec4<f32>;
    var phi_13877_: bool;
    var local_38_: vec4<f32>;
    var phi_13894_: bool;
    var local_39_: vec4<f32>;
    var phi_13923_: bool;
    var local_40_: vec4<f32>;
    var phi_13940_: bool;
    var local_41_: vec4<f32>;
    var phi_13957_: bool;
    var local_42_: vec4<f32>;
    var phi_13974_: bool;
    var local_43_: vec4<f32>;
    var phi_14028_: bool;
    var local_44_: vec4<f32>;
    var phi_14045_: bool;
    var local_45_: vec4<f32>;
    var phi_14062_: bool;
    var local_46_: vec4<f32>;
    var phi_14079_: bool;
    var local_47_: vec4<f32>;
    var phi_14108_: bool;
    var local_48_: vec4<f32>;
    var phi_14125_: bool;
    var local_49_: vec4<f32>;
    var phi_14142_: bool;
    var local_50_: vec4<f32>;
    var phi_14159_: bool;
    var local_51_: f32;
    var local_52_: f32;
    var local_53_: f32;
    var local_54_: f32;
    var local_55_: vec4<f32>;
    var local_56_: vec4<f32>;
    var local_57_: vec4<f32>;
    var local_58_: vec4<f32>;

    switch bitcast<i32>(0u) {
        default: {
            let _e96_ = wg_id_1_;
            let _e97_ = local_id_1_;
            let _e99_ = arrayLength((&inputs.member));
            let _e101_ = arrayLength((&mod_inputs.member));
            let _e103_ = arrayLength((&stage_params.member));
            let _e105_ = arrayLength((&tile_checkpoints.member));
            let _e107_ = arrayLength((&outputs.member));
            let _e109_ = arrayLength((&aux_outputs.member));
            let _e111_ = (_e97_.x & 255u);
            let _e116_ = uniforms.member.member_2_;
            let _e119_ = uniforms.member.member_3_;
            let _e122_ = uniforms.member.member;
            let _e125_ = uniforms.member.member_1_;
            if (_e96_.y >= _e116_) {
            } else {
                if (_e96_.z >= _e119_) {
                } else {
                    if (_e125_ == 0u) {
                    } else {
                        if (_e122_ == 0u) {
                        } else {
                            let _e131_ = ((_e96_.z * _e116_) + _e96_.y);
                            let _e134_ = uniforms.member.member_7_;
                            let _e136_ = ((_e134_ & 1u) != 0u);
                            let _e140_ = ((_e134_ & 4u) != 0u);
                            let _e142_ = ((_e134_ & 8u) != 0u);
                            let _e145_ = uniforms.member.member_6_;
                            let _e146_ = select(2u, 1u, _e136_);
                            let _e147_ = select(4u, 2u, _e136_);
                            let _e148_ = select(6u, 3u, _e136_);
                            let _e149_ = (_e131_ * 20u);
                            let _e150_ = (_e149_ < _e103_);
                            if _e150_ {
                                if _e150_ {
                                } else {
                                    break;
                                }
                                let _e153_ = stage_params.member[_e149_];
                                phi_206_ = _e153_;
                            } else {
                                phi_206_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e155_ = phi_206_;
                            let _e156_ = (_e149_ + 1u);
                            let _e157_ = (_e156_ < _e103_);
                            if _e157_ {
                                if _e157_ {
                                } else {
                                    break;
                                }
                                let _e160_ = stage_params.member[_e156_];
                                phi_219_ = _e160_;
                            } else {
                                phi_219_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e162_ = phi_219_;
                            let _e163_ = (_e149_ + 2u);
                            let _e164_ = (_e163_ < _e103_);
                            if _e164_ {
                                if _e164_ {
                                } else {
                                    break;
                                }
                                let _e167_ = stage_params.member[_e163_];
                                phi_232_ = _e167_;
                            } else {
                                phi_232_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e169_ = phi_232_;
                            let _e170_ = (_e149_ + 3u);
                            let _e171_ = (_e170_ < _e103_);
                            if _e171_ {
                                if _e171_ {
                                } else {
                                    break;
                                }
                                let _e174_ = stage_params.member[_e170_];
                                phi_245_ = _e174_;
                            } else {
                                phi_245_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e176_ = phi_245_;
                            let _e177_ = (_e149_ + 4u);
                            let _e178_ = (_e177_ < _e103_);
                            if _e178_ {
                                if _e178_ {
                                } else {
                                    break;
                                }
                                let _e181_ = stage_params.member[_e177_];
                                phi_258_ = _e181_;
                            } else {
                                phi_258_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e183_ = phi_258_;
                            let _e184_ = (_e149_ + 5u);
                            let _e185_ = (_e184_ < _e103_);
                            if _e185_ {
                                if _e185_ {
                                } else {
                                    break;
                                }
                                let _e188_ = stage_params.member[_e184_];
                                phi_271_ = _e188_;
                            } else {
                                phi_271_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e190_ = phi_271_;
                            let _e191_ = (_e149_ + 6u);
                            let _e192_ = (_e191_ < _e103_);
                            if _e192_ {
                                if _e192_ {
                                } else {
                                    break;
                                }
                                let _e195_ = stage_params.member[_e191_];
                                phi_284_ = _e195_;
                            } else {
                                phi_284_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e197_ = phi_284_;
                            let _e198_ = (_e149_ + 7u);
                            let _e199_ = (_e198_ < _e103_);
                            if _e199_ {
                                if _e199_ {
                                } else {
                                    break;
                                }
                                let _e202_ = stage_params.member[_e198_];
                                phi_297_ = _e202_;
                            } else {
                                phi_297_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e204_ = phi_297_;
                            let _e205_ = (_e149_ + 8u);
                            let _e206_ = (_e205_ < _e103_);
                            if _e206_ {
                                if _e206_ {
                                } else {
                                    break;
                                }
                                let _e209_ = stage_params.member[_e205_];
                                phi_310_ = _e209_;
                            } else {
                                phi_310_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e211_ = phi_310_;
                            let _e212_ = (_e149_ + 9u);
                            let _e213_ = (_e212_ < _e103_);
                            if _e213_ {
                                if _e213_ {
                                } else {
                                    break;
                                }
                                let _e216_ = stage_params.member[_e212_];
                                phi_323_ = _e216_;
                            } else {
                                phi_323_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e218_ = phi_323_;
                            let _e219_ = (_e149_ + 10u);
                            let _e220_ = (_e219_ < _e103_);
                            if _e220_ {
                                if _e220_ {
                                } else {
                                    break;
                                }
                                let _e223_ = stage_params.member[_e219_];
                                phi_336_ = _e223_;
                            } else {
                                phi_336_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e225_ = phi_336_;
                            let _e226_ = (_e149_ + 11u);
                            let _e227_ = (_e226_ < _e103_);
                            if _e227_ {
                                if _e227_ {
                                } else {
                                    break;
                                }
                                let _e230_ = stage_params.member[_e226_];
                                phi_349_ = _e230_;
                            } else {
                                phi_349_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e232_ = phi_349_;
                            let _e233_ = (_e149_ + 12u);
                            let _e234_ = (_e233_ < _e103_);
                            if _e234_ {
                                if _e234_ {
                                } else {
                                    break;
                                }
                                let _e237_ = stage_params.member[_e233_];
                                phi_362_ = _e237_;
                            } else {
                                phi_362_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e239_ = phi_362_;
                            let _e241_ = (_e149_ + 13u);
                            let _e242_ = (_e241_ < _e103_);
                            if _e242_ {
                                if _e242_ {
                                } else {
                                    break;
                                }
                                let _e245_ = stage_params.member[_e241_];
                                phi_376_ = _e245_;
                            } else {
                                phi_376_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e247_ = phi_376_;
                            let _e248_ = (_e149_ + 14u);
                            let _e249_ = (_e248_ < _e103_);
                            if _e249_ {
                                if _e249_ {
                                } else {
                                    break;
                                }
                                let _e252_ = stage_params.member[_e248_];
                                phi_389_ = _e252_;
                            } else {
                                phi_389_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e254_ = phi_389_;
                            let _e255_ = (_e149_ + 15u);
                            let _e256_ = (_e255_ < _e103_);
                            if _e256_ {
                                if _e256_ {
                                } else {
                                    break;
                                }
                                let _e259_ = stage_params.member[_e255_];
                                phi_402_ = _e259_;
                            } else {
                                phi_402_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e261_ = phi_402_;
                            let _e262_ = (_e149_ + 16u);
                            let _e263_ = (_e262_ < _e103_);
                            if _e263_ {
                                if _e263_ {
                                } else {
                                    break;
                                }
                                let _e266_ = stage_params.member[_e262_];
                                phi_415_ = _e266_;
                            } else {
                                phi_415_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e268_ = phi_415_;
                            let _e269_ = (_e149_ + 17u);
                            let _e270_ = (_e269_ < _e103_);
                            if _e270_ {
                                if _e270_ {
                                } else {
                                    break;
                                }
                                let _e273_ = stage_params.member[_e269_];
                                phi_428_ = _e273_;
                            } else {
                                phi_428_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e275_ = phi_428_;
                            let _e276_ = (_e149_ + 18u);
                            let _e277_ = (_e276_ < _e103_);
                            if _e277_ {
                                if _e277_ {
                                } else {
                                    break;
                                }
                                let _e280_ = stage_params.member[_e276_];
                                phi_441_ = _e280_;
                            } else {
                                phi_441_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e282_ = phi_441_;
                            let _e285_ = ((_e131_ * (_e125_ + 1u)) * 4u);
                            if _e142_ {
                                let _e288_ = uniforms.member.member_5_;
                                if (_e288_ == 0u) {
                                    let _e1017_ = uniforms.member.member_4_;
                                    let _e1019_ = (_e1017_ + _e96_.x);
                                    if (_e1019_ < _e125_) {
                                        if (_e145_ == 2u) {
                                            phi_482_ = _e148_;
                                        } else {
                                            phi_482_ = _e146_;
                                        }
                                        let _e1023_ = phi_482_;
                                        let _e1024_ = (_e1019_ * 256u);
                                        let _e1025_ = (_e1024_ + _e111_);
                                        let _e1026_ = (_e1025_ < _e122_);
                                        if (_e1024_ >= _e122_) {
                                            phi_496_ = 0u;
                                        } else {
                                            let _e1028_ = (_e122_ - _e1024_);
                                            phi_496_ = select(_e1028_, 256u, (_e1028_ > 256u));
                                        }
                                        let _e1032_ = phi_496_;
                                        let _e1033_ = (_e131_ * _e122_);
                                        let _e1034_ = (_e1033_ + _e1025_);
                                        if _e1026_ {
                                            if (_e145_ == 0u) {
                                                let _e1129_ = (((_e96_.z * _e122_) + _e1025_) * _e146_);
                                                let _e1130_ = (_e1129_ < _e99_);
                                                if _e1130_ {
                                                    if _e1130_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e1133_ = inputs.member[_e1129_];
                                                    phi_520_ = _e1133_;
                                                } else {
                                                    phi_520_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e1135_ = phi_520_;
                                                if _e136_ {
                                                    phi_537_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                } else {
                                                    let _e1136_ = (_e1129_ + 1u);
                                                    let _e1137_ = (_e1136_ < _e99_);
                                                    if _e1137_ {
                                                        if _e1137_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e1140_ = inputs.member[_e1136_];
                                                        phi_536_ = _e1140_;
                                                    } else {
                                                        phi_536_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1142_ = phi_536_;
                                                    phi_537_ = _e1142_;
                                                }
                                                let _e1144_ = phi_537_;
                                                if _e136_ {
                                                    let _e1351_ = bitcast<u32>(_e1135_.x);
                                                    let _e1352_ = (_e1351_ & 2139095040u);
                                                    if (_e1352_ == 2139095040u) {
                                                        phi_552_ = true;
                                                    } else {
                                                        phi_552_ = (_e1352_ == 0u);
                                                    }
                                                    let _e1356_ = phi_552_;
                                                    let _e1358_ = bitcast<f32>(select(_e1351_, 0u, _e1356_));
                                                    let _e1360_ = bitcast<u32>(_e1135_.y);
                                                    let _e1361_ = (_e1360_ & 2139095040u);
                                                    if (_e1361_ == 2139095040u) {
                                                        phi_569_ = true;
                                                    } else {
                                                        phi_569_ = (_e1361_ == 0u);
                                                    }
                                                    let _e1365_ = phi_569_;
                                                    let _e1367_ = bitcast<f32>(select(_e1360_, 0u, _e1365_));
                                                    let _e1369_ = bitcast<u32>(_e1135_.z);
                                                    let _e1370_ = (_e1369_ & 2139095040u);
                                                    if (_e1370_ == 2139095040u) {
                                                        phi_586_ = true;
                                                    } else {
                                                        phi_586_ = (_e1370_ == 0u);
                                                    }
                                                    let _e1374_ = phi_586_;
                                                    let _e1376_ = bitcast<f32>(select(_e1369_, 0u, _e1374_));
                                                    let _e1409_ = bitcast<u32>((((_e247_.x * _e1358_) + (_e261_.x * _e1367_)) + (_e275_.x * _e1376_)));
                                                    let _e1410_ = (_e1409_ & 2139095040u);
                                                    if (_e1410_ == 2139095040u) {
                                                        phi_634_ = true;
                                                    } else {
                                                        phi_634_ = (_e1410_ == 0u);
                                                    }
                                                    let _e1414_ = phi_634_;
                                                    let _e1417_ = bitcast<u32>((((_e247_.y * _e1358_) + (_e261_.y * _e1367_)) + (_e275_.y * _e1376_)));
                                                    let _e1418_ = (_e1417_ & 2139095040u);
                                                    if (_e1418_ == 2139095040u) {
                                                        phi_650_ = true;
                                                    } else {
                                                        phi_650_ = (_e1418_ == 0u);
                                                    }
                                                    let _e1422_ = phi_650_;
                                                    let _e1425_ = bitcast<u32>((((_e247_.z * _e1358_) + (_e261_.z * _e1367_)) + (_e275_.z * _e1376_)));
                                                    let _e1426_ = (_e1425_ & 2139095040u);
                                                    if (_e1426_ == 2139095040u) {
                                                        phi_666_ = true;
                                                    } else {
                                                        phi_666_ = (_e1426_ == 0u);
                                                    }
                                                    let _e1430_ = phi_666_;
                                                    let _e1433_ = bitcast<u32>((((_e247_.w * _e1358_) + (_e261_.w * _e1367_)) + (_e275_.w * _e1376_)));
                                                    let _e1434_ = (_e1433_ & 2139095040u);
                                                    if (_e1434_ == 2139095040u) {
                                                        phi_682_ = true;
                                                    } else {
                                                        phi_682_ = (_e1434_ == 0u);
                                                    }
                                                    let _e1438_ = phi_682_;
                                                    let _e1441_ = vec4<f32>(bitcast<f32>(select(_e1409_, 0u, _e1414_)), bitcast<f32>(select(_e1417_, 0u, _e1422_)), bitcast<f32>(select(_e1425_, 0u, _e1430_)), bitcast<f32>(select(_e1433_, 0u, _e1438_)));
                                                    phi_1007_ = type_27_(_e1441_, _e1441_);
                                                } else {
                                                    let _e1146_ = bitcast<u32>(_e1135_.x);
                                                    let _e1147_ = (_e1146_ & 2139095040u);
                                                    if (_e1147_ == 2139095040u) {
                                                        phi_701_ = true;
                                                    } else {
                                                        phi_701_ = (_e1147_ == 0u);
                                                    }
                                                    let _e1151_ = phi_701_;
                                                    let _e1153_ = bitcast<f32>(select(_e1146_, 0u, _e1151_));
                                                    let _e1155_ = bitcast<u32>(_e1135_.y);
                                                    let _e1156_ = (_e1155_ & 2139095040u);
                                                    if (_e1156_ == 2139095040u) {
                                                        phi_718_ = true;
                                                    } else {
                                                        phi_718_ = (_e1156_ == 0u);
                                                    }
                                                    let _e1160_ = phi_718_;
                                                    let _e1162_ = bitcast<f32>(select(_e1155_, 0u, _e1160_));
                                                    let _e1164_ = bitcast<u32>(_e1135_.z);
                                                    let _e1165_ = (_e1164_ & 2139095040u);
                                                    if (_e1165_ == 2139095040u) {
                                                        phi_735_ = true;
                                                    } else {
                                                        phi_735_ = (_e1165_ == 0u);
                                                    }
                                                    let _e1169_ = phi_735_;
                                                    let _e1171_ = bitcast<f32>(select(_e1164_, 0u, _e1169_));
                                                    let _e1173_ = bitcast<u32>(_e1135_.w);
                                                    let _e1174_ = (_e1173_ & 2139095040u);
                                                    if (_e1174_ == 2139095040u) {
                                                        phi_752_ = true;
                                                    } else {
                                                        phi_752_ = (_e1174_ == 0u);
                                                    }
                                                    let _e1178_ = phi_752_;
                                                    let _e1180_ = bitcast<f32>(select(_e1173_, 0u, _e1178_));
                                                    let _e1182_ = bitcast<u32>(_e1144_.x);
                                                    let _e1183_ = (_e1182_ & 2139095040u);
                                                    if (_e1183_ == 2139095040u) {
                                                        phi_769_ = true;
                                                    } else {
                                                        phi_769_ = (_e1183_ == 0u);
                                                    }
                                                    let _e1187_ = phi_769_;
                                                    let _e1189_ = bitcast<f32>(select(_e1182_, 0u, _e1187_));
                                                    let _e1191_ = bitcast<u32>(_e1144_.y);
                                                    let _e1192_ = (_e1191_ & 2139095040u);
                                                    if (_e1192_ == 2139095040u) {
                                                        phi_786_ = true;
                                                    } else {
                                                        phi_786_ = (_e1192_ == 0u);
                                                    }
                                                    let _e1196_ = phi_786_;
                                                    let _e1198_ = bitcast<f32>(select(_e1191_, 0u, _e1196_));
                                                    let _e1200_ = (0.5f * (_e1153_ + _e1162_));
                                                    let _e1202_ = (0.5f * (_e1153_ - _e1162_));
                                                    let _e1204_ = (0.5f * (_e1171_ + _e1180_));
                                                    let _e1206_ = (0.5f * (_e1171_ - _e1180_));
                                                    let _e1208_ = (0.5f * (_e1189_ + _e1198_));
                                                    let _e1210_ = (0.5f * (_e1189_ - _e1198_));
                                                    let _e1239_ = (((_e247_.x * _e1200_) + (_e261_.x * _e1204_)) + (_e275_.x * _e1208_));
                                                    let _e1240_ = (((_e247_.y * _e1200_) + (_e261_.y * _e1204_)) + (_e275_.y * _e1208_));
                                                    let _e1241_ = (((_e247_.z * _e1200_) + (_e261_.z * _e1204_)) + (_e275_.z * _e1208_));
                                                    let _e1242_ = (((_e247_.w * _e1200_) + (_e261_.w * _e1204_)) + (_e275_.w * _e1208_));
                                                    let _e1271_ = (((_e254_.x * _e1202_) + (_e268_.x * _e1206_)) + (_e282_.x * _e1210_));
                                                    let _e1272_ = (((_e254_.y * _e1202_) + (_e268_.y * _e1206_)) + (_e282_.y * _e1210_));
                                                    let _e1273_ = (((_e254_.z * _e1202_) + (_e268_.z * _e1206_)) + (_e282_.z * _e1210_));
                                                    let _e1274_ = (((_e254_.w * _e1202_) + (_e268_.w * _e1206_)) + (_e282_.w * _e1210_));
                                                    let _e1279_ = bitcast<u32>((_e1239_ + _e1271_));
                                                    let _e1280_ = (_e1279_ & 2139095040u);
                                                    if (_e1280_ == 2139095040u) {
                                                        phi_882_ = true;
                                                    } else {
                                                        phi_882_ = (_e1280_ == 0u);
                                                    }
                                                    let _e1284_ = phi_882_;
                                                    let _e1287_ = bitcast<u32>((_e1240_ + _e1272_));
                                                    let _e1288_ = (_e1287_ & 2139095040u);
                                                    if (_e1288_ == 2139095040u) {
                                                        phi_898_ = true;
                                                    } else {
                                                        phi_898_ = (_e1288_ == 0u);
                                                    }
                                                    let _e1292_ = phi_898_;
                                                    let _e1295_ = bitcast<u32>((_e1241_ + _e1273_));
                                                    let _e1296_ = (_e1295_ & 2139095040u);
                                                    if (_e1296_ == 2139095040u) {
                                                        phi_914_ = true;
                                                    } else {
                                                        phi_914_ = (_e1296_ == 0u);
                                                    }
                                                    let _e1300_ = phi_914_;
                                                    let _e1303_ = bitcast<u32>((_e1242_ + _e1274_));
                                                    let _e1304_ = (_e1303_ & 2139095040u);
                                                    if (_e1304_ == 2139095040u) {
                                                        phi_930_ = true;
                                                    } else {
                                                        phi_930_ = (_e1304_ == 0u);
                                                    }
                                                    let _e1308_ = phi_930_;
                                                    let _e1316_ = bitcast<u32>((_e1239_ - _e1271_));
                                                    let _e1317_ = (_e1316_ & 2139095040u);
                                                    if (_e1317_ == 2139095040u) {
                                                        phi_951_ = true;
                                                    } else {
                                                        phi_951_ = (_e1317_ == 0u);
                                                    }
                                                    let _e1321_ = phi_951_;
                                                    let _e1324_ = bitcast<u32>((_e1240_ - _e1272_));
                                                    let _e1325_ = (_e1324_ & 2139095040u);
                                                    if (_e1325_ == 2139095040u) {
                                                        phi_967_ = true;
                                                    } else {
                                                        phi_967_ = (_e1325_ == 0u);
                                                    }
                                                    let _e1329_ = phi_967_;
                                                    let _e1332_ = bitcast<u32>((_e1241_ - _e1273_));
                                                    let _e1333_ = (_e1332_ & 2139095040u);
                                                    if (_e1333_ == 2139095040u) {
                                                        phi_983_ = true;
                                                    } else {
                                                        phi_983_ = (_e1333_ == 0u);
                                                    }
                                                    let _e1337_ = phi_983_;
                                                    let _e1340_ = bitcast<u32>((_e1242_ - _e1274_));
                                                    let _e1341_ = (_e1340_ & 2139095040u);
                                                    if (_e1341_ == 2139095040u) {
                                                        phi_999_ = true;
                                                    } else {
                                                        phi_999_ = (_e1341_ == 0u);
                                                    }
                                                    let _e1345_ = phi_999_;
                                                    phi_1007_ = type_27_(vec4<f32>(bitcast<f32>(select(_e1279_, 0u, _e1284_)), bitcast<f32>(select(_e1287_, 0u, _e1292_)), bitcast<f32>(select(_e1295_, 0u, _e1300_)), bitcast<f32>(select(_e1303_, 0u, _e1308_))), vec4<f32>(bitcast<f32>(select(_e1316_, 0u, _e1321_)), bitcast<f32>(select(_e1324_, 0u, _e1329_)), bitcast<f32>(select(_e1332_, 0u, _e1337_)), bitcast<f32>(select(_e1340_, 0u, _e1345_))));
                                                }
                                                let _e1444_ = phi_1007_;
                                                phi_1177_ = _e1444_;
                                            } else {
                                                let _e1036_ = (_e1034_ * _e146_);
                                                let _e1037_ = (_e1036_ < _e99_);
                                                if _e1037_ {
                                                    if _e1037_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e1040_ = inputs.member[_e1036_];
                                                    phi_1020_ = _e1040_;
                                                } else {
                                                    phi_1020_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e1042_ = phi_1020_;
                                                let _e1044_ = bitcast<u32>(_e1042_.x);
                                                let _e1045_ = (_e1044_ & 2139095040u);
                                                if (_e1045_ == 2139095040u) {
                                                    phi_1032_ = true;
                                                } else {
                                                    phi_1032_ = (_e1045_ == 0u);
                                                }
                                                let _e1049_ = phi_1032_;
                                                let _e1053_ = bitcast<u32>(_e1042_.y);
                                                let _e1054_ = (_e1053_ & 2139095040u);
                                                if (_e1054_ == 2139095040u) {
                                                    phi_1049_ = true;
                                                } else {
                                                    phi_1049_ = (_e1054_ == 0u);
                                                }
                                                let _e1058_ = phi_1049_;
                                                let _e1062_ = bitcast<u32>(_e1042_.z);
                                                let _e1063_ = (_e1062_ & 2139095040u);
                                                if (_e1063_ == 2139095040u) {
                                                    phi_1066_ = true;
                                                } else {
                                                    phi_1066_ = (_e1063_ == 0u);
                                                }
                                                let _e1067_ = phi_1066_;
                                                let _e1071_ = bitcast<u32>(_e1042_.w);
                                                let _e1072_ = (_e1071_ & 2139095040u);
                                                if (_e1072_ == 2139095040u) {
                                                    phi_1083_ = true;
                                                } else {
                                                    phi_1083_ = (_e1072_ == 0u);
                                                }
                                                let _e1076_ = phi_1083_;
                                                if _e136_ {
                                                    phi_1175_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                } else {
                                                    let _e1080_ = (_e1036_ + 1u);
                                                    let _e1081_ = (_e1080_ < _e99_);
                                                    if _e1081_ {
                                                        if _e1081_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e1084_ = inputs.member[_e1080_];
                                                        phi_1105_ = _e1084_;
                                                    } else {
                                                        phi_1105_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1086_ = phi_1105_;
                                                    let _e1088_ = bitcast<u32>(_e1086_.x);
                                                    let _e1089_ = (_e1088_ & 2139095040u);
                                                    if (_e1089_ == 2139095040u) {
                                                        phi_1117_ = true;
                                                    } else {
                                                        phi_1117_ = (_e1089_ == 0u);
                                                    }
                                                    let _e1093_ = phi_1117_;
                                                    let _e1097_ = bitcast<u32>(_e1086_.y);
                                                    let _e1098_ = (_e1097_ & 2139095040u);
                                                    if (_e1098_ == 2139095040u) {
                                                        phi_1134_ = true;
                                                    } else {
                                                        phi_1134_ = (_e1098_ == 0u);
                                                    }
                                                    let _e1102_ = phi_1134_;
                                                    let _e1106_ = bitcast<u32>(_e1086_.z);
                                                    let _e1107_ = (_e1106_ & 2139095040u);
                                                    if (_e1107_ == 2139095040u) {
                                                        phi_1151_ = true;
                                                    } else {
                                                        phi_1151_ = (_e1107_ == 0u);
                                                    }
                                                    let _e1111_ = phi_1151_;
                                                    let _e1115_ = bitcast<u32>(_e1086_.w);
                                                    let _e1116_ = (_e1115_ & 2139095040u);
                                                    if (_e1116_ == 2139095040u) {
                                                        phi_1168_ = true;
                                                    } else {
                                                        phi_1168_ = (_e1116_ == 0u);
                                                    }
                                                    let _e1120_ = phi_1168_;
                                                    phi_1175_ = vec4<f32>(bitcast<f32>(select(_e1088_, 0u, _e1093_)), bitcast<f32>(select(_e1097_, 0u, _e1102_)), bitcast<f32>(select(_e1106_, 0u, _e1111_)), bitcast<f32>(select(_e1115_, 0u, _e1120_)));
                                                }
                                                let _e1125_ = phi_1175_;
                                                phi_1177_ = type_27_(vec4<f32>(bitcast<f32>(select(_e1044_, 0u, _e1049_)), bitcast<f32>(select(_e1053_, 0u, _e1058_)), bitcast<f32>(select(_e1062_, 0u, _e1067_)), bitcast<f32>(select(_e1071_, 0u, _e1076_))), _e1125_);
                                            }
                                            let _e1446_ = phi_1177_;
                                            phi_1179_ = _e1446_;
                                        } else {
                                            phi_1179_ = type_27_(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                        }
                                        let _e1448_ = phi_1179_;
                                        if _e1026_ {
                                            if _e140_ {
                                                let _e1451_ = (_e1034_ * _e147_);
                                                if _e136_ {
                                                    let _e1479_ = (_e1451_ < _e101_);
                                                    if _e1479_ {
                                                        if _e1479_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e1482_ = mod_inputs.member[_e1451_];
                                                        phi_1203_ = _e1482_;
                                                    } else {
                                                        phi_1203_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1484_ = phi_1203_;
                                                    let _e1485_ = (_e1451_ + 1u);
                                                    let _e1486_ = (_e1485_ < _e101_);
                                                    if _e1486_ {
                                                        if _e1486_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e1489_ = mod_inputs.member[_e1485_];
                                                        phi_1216_ = _e1489_;
                                                    } else {
                                                        phi_1216_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1491_ = phi_1216_;
                                                    phi_1268_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    phi_1269_ = _e1491_;
                                                    phi_1270_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    phi_1271_ = _e1484_;
                                                } else {
                                                    let _e1452_ = (_e1451_ < _e101_);
                                                    if _e1452_ {
                                                        if _e1452_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e1455_ = mod_inputs.member[_e1451_];
                                                        phi_1228_ = _e1455_;
                                                    } else {
                                                        phi_1228_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1457_ = phi_1228_;
                                                    let _e1458_ = (_e1451_ + 1u);
                                                    let _e1459_ = (_e1458_ < _e101_);
                                                    if _e1459_ {
                                                        if _e1459_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e1462_ = mod_inputs.member[_e1458_];
                                                        phi_1241_ = _e1462_;
                                                    } else {
                                                        phi_1241_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1464_ = phi_1241_;
                                                    let _e1465_ = (_e1451_ + 2u);
                                                    let _e1466_ = (_e1465_ < _e101_);
                                                    if _e1466_ {
                                                        if _e1466_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e1469_ = mod_inputs.member[_e1465_];
                                                        phi_1254_ = _e1469_;
                                                    } else {
                                                        phi_1254_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1471_ = phi_1254_;
                                                    let _e1472_ = (_e1451_ + 3u);
                                                    let _e1473_ = (_e1472_ < _e101_);
                                                    if _e1473_ {
                                                        if _e1473_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e1476_ = mod_inputs.member[_e1472_];
                                                        phi_1267_ = _e1476_;
                                                    } else {
                                                        phi_1267_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1478_ = phi_1267_;
                                                    phi_1268_ = _e1478_;
                                                    phi_1269_ = _e1471_;
                                                    phi_1270_ = _e1464_;
                                                    phi_1271_ = _e1457_;
                                                }
                                                let _e1493_ = phi_1268_;
                                                let _e1495_ = phi_1269_;
                                                let _e1497_ = phi_1270_;
                                                let _e1499_ = phi_1271_;
                                                phi_1272_ = _e1493_;
                                                phi_1273_ = _e1495_;
                                                phi_1274_ = _e1497_;
                                                phi_1275_ = _e1499_;
                                            } else {
                                                phi_1272_ = vec4<f32>();
                                                phi_1273_ = vec4<f32>();
                                                phi_1274_ = vec4<f32>();
                                                phi_1275_ = vec4<f32>();
                                            }
                                            let _e1501_ = phi_1272_;
                                            let _e1503_ = phi_1273_;
                                            let _e1505_ = phi_1274_;
                                            let _e1507_ = phi_1275_;
                                            phi_1277_ = _e1501_;
                                            phi_1278_ = _e1503_;
                                            phi_1279_ = _e1505_;
                                            phi_1280_ = _e1507_;
                                            phi_1281_ = select(true, false, _e140_);
                                        } else {
                                            phi_1277_ = vec4<f32>();
                                            phi_1278_ = vec4<f32>();
                                            phi_1279_ = vec4<f32>();
                                            phi_1280_ = vec4<f32>();
                                            phi_1281_ = true;
                                        }
                                        let _e1510_ = phi_1277_;
                                        let _e1512_ = phi_1278_;
                                        let _e1514_ = phi_1279_;
                                        let _e1516_ = phi_1280_;
                                        let _e1518_ = phi_1281_;
                                        let _e1519_ = vec4(_e1518_);
                                        let _e1520_ = select(_e1510_, vec4<f32>(0f, 0f, 0f, 0f), _e1519_);
                                        let _e1521_ = select(_e1512_, vec4<f32>(0f, 0f, 0f, 0f), _e1519_);
                                        let _e1522_ = select(_e1514_, vec4<f32>(0f, 0f, 0f, 0f), _e1519_);
                                        let _e1523_ = select(_e1516_, vec4<f32>(0f, 0f, 0f, 0f), _e1519_);
                                        phi_14392_ = false;
                                        phi_1290_ = 0u;
                                        loop {
                                            let _e1525_ = phi_14392_;
                                            let _e1527_ = phi_1290_;
                                            let _e1528_ = (_e1527_ < 4u);
                                            if _e1528_ {
                                                let _e1529_ = (_e1527_ & 3u);
                                                switch bitcast<i32>(_e1529_) {
                                                    case 0: {
                                                        phi_1309_ = _e155_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1309_ = _e155_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1309_ = _e155_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1309_ = _e155_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1536_ = phi_1309_;
                                                let _e1537_ = bitcast<u32>(_e1536_);
                                                let _e1538_ = (_e1537_ & 2139095040u);
                                                let _e1539_ = (_e1538_ == 2139095040u);
                                                if _e1539_ {
                                                    if ((_e1537_ & 2147483647u) > 2139095040u) {
                                                        phi_1375_ = 0.00001f;
                                                    } else {
                                                        if ((_e1537_ & 2147483648u) == 0u) {
                                                            phi_1374_ = 64f;
                                                        } else {
                                                            phi_1374_ = 0.00001f;
                                                        }
                                                        let _e1556_ = phi_1374_;
                                                        phi_1375_ = _e1556_;
                                                    }
                                                    let _e1558_ = phi_1375_;
                                                    phi_1434_ = _e1558_;
                                                } else {
                                                    if (_e1536_ < 0.00001f) {
                                                        phi_1433_ = 0.00001f;
                                                    } else {
                                                        if (_e1536_ > 64f) {
                                                            phi_1432_ = 64f;
                                                        } else {
                                                            if _e1539_ {
                                                                phi_1426_ = true;
                                                            } else {
                                                                phi_1426_ = (_e1538_ == 0u);
                                                            }
                                                            let _e1544_ = phi_1426_;
                                                            phi_1432_ = bitcast<f32>(select(_e1537_, 0u, _e1544_));
                                                        }
                                                        let _e1548_ = phi_1432_;
                                                        phi_1433_ = _e1548_;
                                                    }
                                                    let _e1550_ = phi_1433_;
                                                    phi_1434_ = _e1550_;
                                                }
                                                let _e1560_ = phi_1434_;
                                                switch bitcast<i32>(_e1529_) {
                                                    case 0: {
                                                        phi_1445_ = _e162_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1445_ = _e162_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1445_ = _e162_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1445_ = _e162_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1567_ = phi_1445_;
                                                let _e1568_ = bitcast<u32>(_e1567_);
                                                let _e1569_ = (_e1568_ & 2139095040u);
                                                let _e1570_ = (_e1569_ == 2139095040u);
                                                if _e1570_ {
                                                    if ((_e1568_ & 2147483647u) > 2139095040u) {
                                                        phi_1511_ = 0f;
                                                    } else {
                                                        if ((_e1568_ & 2147483648u) == 0u) {
                                                            phi_1510_ = 8f;
                                                        } else {
                                                            phi_1510_ = 0f;
                                                        }
                                                        let _e1587_ = phi_1510_;
                                                        phi_1511_ = _e1587_;
                                                    }
                                                    let _e1589_ = phi_1511_;
                                                    phi_1570_ = _e1589_;
                                                } else {
                                                    if (_e1567_ < 0f) {
                                                        phi_1569_ = 0f;
                                                    } else {
                                                        if (_e1567_ > 8f) {
                                                            phi_1568_ = 8f;
                                                        } else {
                                                            if _e1570_ {
                                                                phi_1562_ = true;
                                                            } else {
                                                                phi_1562_ = (_e1569_ == 0u);
                                                            }
                                                            let _e1575_ = phi_1562_;
                                                            phi_1568_ = bitcast<f32>(select(_e1568_, 0u, _e1575_));
                                                        }
                                                        let _e1579_ = phi_1568_;
                                                        phi_1569_ = _e1579_;
                                                    }
                                                    let _e1581_ = phi_1569_;
                                                    phi_1570_ = _e1581_;
                                                }
                                                let _e1591_ = phi_1570_;
                                                switch bitcast<i32>(_e1529_) {
                                                    case 0: {
                                                        phi_1581_ = _e169_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1581_ = _e169_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1581_ = _e169_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1581_ = _e169_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1598_ = phi_1581_;
                                                let _e1599_ = bitcast<u32>(_e1598_);
                                                let _e1600_ = (_e1599_ & 2139095040u);
                                                let _e1601_ = (_e1600_ == 2139095040u);
                                                if _e1601_ {
                                                    if ((_e1599_ & 2147483647u) > 2139095040u) {
                                                        phi_1648_ = 0f;
                                                    } else {
                                                        if ((_e1599_ & 2147483648u) == 0u) {
                                                            phi_1647_ = 5f;
                                                        } else {
                                                            phi_1647_ = -5f;
                                                        }
                                                        let _e1618_ = phi_1647_;
                                                        phi_1648_ = _e1618_;
                                                    }
                                                    let _e1620_ = phi_1648_;
                                                    phi_1707_ = _e1620_;
                                                } else {
                                                    if (_e1598_ < -5f) {
                                                        phi_1706_ = -5f;
                                                    } else {
                                                        if (_e1598_ > 5f) {
                                                            phi_1705_ = 5f;
                                                        } else {
                                                            if _e1601_ {
                                                                phi_1699_ = true;
                                                            } else {
                                                                phi_1699_ = (_e1600_ == 0u);
                                                            }
                                                            let _e1606_ = phi_1699_;
                                                            phi_1705_ = bitcast<f32>(select(_e1599_, 0u, _e1606_));
                                                        }
                                                        let _e1610_ = phi_1705_;
                                                        phi_1706_ = _e1610_;
                                                    }
                                                    let _e1612_ = phi_1706_;
                                                    phi_1707_ = _e1612_;
                                                }
                                                let _e1622_ = phi_1707_;
                                                switch bitcast<i32>(_e1529_) {
                                                    case 0: {
                                                        phi_1718_ = _e176_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1718_ = _e176_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1718_ = _e176_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1718_ = _e176_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1629_ = phi_1718_;
                                                let _e1630_ = bitcast<u32>(_e1629_);
                                                let _e1631_ = (_e1630_ & 2139095040u);
                                                let _e1632_ = (_e1631_ == 2139095040u);
                                                if _e1632_ {
                                                    if ((_e1630_ & 2147483647u) > 2139095040u) {
                                                        phi_1785_ = 0f;
                                                    } else {
                                                        if ((_e1630_ & 2147483648u) == 0u) {
                                                            phi_1784_ = 5f;
                                                        } else {
                                                            phi_1784_ = -5f;
                                                        }
                                                        let _e1649_ = phi_1784_;
                                                        phi_1785_ = _e1649_;
                                                    }
                                                    let _e1651_ = phi_1785_;
                                                    phi_1844_ = _e1651_;
                                                } else {
                                                    if (_e1629_ < -5f) {
                                                        phi_1843_ = -5f;
                                                    } else {
                                                        if (_e1629_ > 5f) {
                                                            phi_1842_ = 5f;
                                                        } else {
                                                            if _e1632_ {
                                                                phi_1836_ = true;
                                                            } else {
                                                                phi_1836_ = (_e1631_ == 0u);
                                                            }
                                                            let _e1637_ = phi_1836_;
                                                            phi_1842_ = bitcast<f32>(select(_e1630_, 0u, _e1637_));
                                                        }
                                                        let _e1641_ = phi_1842_;
                                                        phi_1843_ = _e1641_;
                                                    }
                                                    let _e1643_ = phi_1843_;
                                                    phi_1844_ = _e1643_;
                                                }
                                                let _e1653_ = phi_1844_;
                                                switch bitcast<i32>(_e1529_) {
                                                    case 0: {
                                                        phi_1855_ = _e183_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1855_ = _e183_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1855_ = _e183_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1855_ = _e183_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1660_ = phi_1855_;
                                                let _e1661_ = bitcast<u32>(_e1660_);
                                                let _e1662_ = (_e1661_ & 2139095040u);
                                                let _e1663_ = (_e1662_ == 2139095040u);
                                                if _e1663_ {
                                                    if ((_e1661_ & 2147483647u) > 2139095040u) {
                                                        phi_1921_ = 0f;
                                                    } else {
                                                        if ((_e1661_ & 2147483648u) == 0u) {
                                                            phi_1920_ = 16f;
                                                        } else {
                                                            phi_1920_ = 0f;
                                                        }
                                                        let _e1680_ = phi_1920_;
                                                        phi_1921_ = _e1680_;
                                                    }
                                                    let _e1682_ = phi_1921_;
                                                    phi_1980_ = _e1682_;
                                                } else {
                                                    if (_e1660_ < 0f) {
                                                        phi_1979_ = 0f;
                                                    } else {
                                                        if (_e1660_ > 16f) {
                                                            phi_1978_ = 16f;
                                                        } else {
                                                            if _e1663_ {
                                                                phi_1972_ = true;
                                                            } else {
                                                                phi_1972_ = (_e1662_ == 0u);
                                                            }
                                                            let _e1668_ = phi_1972_;
                                                            phi_1978_ = bitcast<f32>(select(_e1661_, 0u, _e1668_));
                                                        }
                                                        let _e1672_ = phi_1978_;
                                                        phi_1979_ = _e1672_;
                                                    }
                                                    let _e1674_ = phi_1979_;
                                                    phi_1980_ = _e1674_;
                                                }
                                                let _e1684_ = phi_1980_;
                                                if _e1026_ {
                                                    switch bitcast<i32>(_e1529_) {
                                                        case 0: {
                                                            phi_1994_ = _e1448_.member.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_1994_ = _e1448_.member.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_1994_ = _e1448_.member.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_1994_ = _e1448_.member.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1691_ = phi_1994_;
                                                    let _e1692_ = bitcast<u32>(_e1691_);
                                                    let _e1693_ = (_e1692_ & 2139095040u);
                                                    if (_e1693_ == 2139095040u) {
                                                        phi_2005_ = true;
                                                    } else {
                                                        phi_2005_ = (_e1693_ == 0u);
                                                    }
                                                    let _e1697_ = phi_2005_;
                                                    phi_2011_ = bitcast<f32>(select(_e1692_, 0u, _e1697_));
                                                } else {
                                                    phi_2011_ = 0f;
                                                }
                                                let _e1701_ = phi_2011_;
                                                if _e1026_ {
                                                    if _e136_ {
                                                        phi_2045_ = f32();
                                                    } else {
                                                        switch bitcast<i32>(_e1529_) {
                                                            case 0: {
                                                                phi_2028_ = _e1448_.member_1_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2028_ = _e1448_.member_1_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2028_ = _e1448_.member_1_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2028_ = _e1448_.member_1_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1708_ = phi_2028_;
                                                        let _e1709_ = bitcast<u32>(_e1708_);
                                                        let _e1710_ = (_e1709_ & 2139095040u);
                                                        if (_e1710_ == 2139095040u) {
                                                            phi_2039_ = true;
                                                        } else {
                                                            phi_2039_ = (_e1710_ == 0u);
                                                        }
                                                        let _e1714_ = phi_2039_;
                                                        phi_2045_ = bitcast<f32>(select(_e1709_, 0u, _e1714_));
                                                    }
                                                    let _e1718_ = phi_2045_;
                                                    phi_2046_ = _e1718_;
                                                } else {
                                                    phi_2046_ = f32();
                                                }
                                                let _e1720_ = phi_2046_;
                                                let _e1722_ = select(_e1720_, 0f, select(true, _e136_, _e1026_));
                                                if _e140_ {
                                                    if (_e1622_ == 0f) {
                                                        let _e1724_ = (_e1653_ == 0f);
                                                        if _e1724_ {
                                                            phi_2064_ = (_e1684_ == 0f);
                                                        } else {
                                                            phi_2064_ = bool();
                                                        }
                                                        let _e1727_ = phi_2064_;
                                                        phi_2066_ = _e1727_;
                                                        phi_2067_ = select(true, false, _e1724_);
                                                    } else {
                                                        phi_2066_ = bool();
                                                        phi_2067_ = true;
                                                    }
                                                    let _e1730_ = phi_2066_;
                                                    let _e1732_ = phi_2067_;
                                                    let _e1733_ = select(_e1730_, false, _e1732_);
                                                    if _e1733_ {
                                                        phi_14708_ = _e1525_;
                                                        phi_4569_ = f32();
                                                        phi_4570_ = f32();
                                                        phi_4571_ = f32();
                                                        phi_4572_ = f32();
                                                        phi_4573_ = f32();
                                                        phi_4574_ = f32();
                                                        phi_4575_ = f32();
                                                        phi_4576_ = f32();
                                                        phi_4577_ = f32();
                                                        phi_4578_ = f32();
                                                        phi_4579_ = f32();
                                                        phi_4580_ = f32();
                                                    } else {
                                                        switch bitcast<i32>(_e1529_) {
                                                            case 0: {
                                                                phi_2085_ = _e1523_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2085_ = _e1523_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2085_ = _e1523_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2085_ = _e1523_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1740_ = phi_2085_;
                                                        switch bitcast<i32>(_e1529_) {
                                                            case 0: {
                                                                phi_2096_ = _e1521_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2096_ = _e1521_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2096_ = _e1521_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2096_ = _e1521_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1747_ = phi_2096_;
                                                        let _e1748_ = bitcast<u32>(_e1740_);
                                                        let _e1749_ = (_e1748_ & 2139095040u);
                                                        let _e1750_ = (_e1749_ == 2139095040u);
                                                        if _e1750_ {
                                                            if ((_e1748_ & 2147483647u) > 2139095040u) {
                                                                phi_2163_ = 0f;
                                                            } else {
                                                                if ((_e1748_ & 2147483648u) == 0u) {
                                                                    phi_2162_ = 64f;
                                                                } else {
                                                                    phi_2162_ = -64f;
                                                                }
                                                                let _e1767_ = phi_2162_;
                                                                phi_2163_ = _e1767_;
                                                            }
                                                            let _e1769_ = phi_2163_;
                                                            phi_2222_ = _e1769_;
                                                        } else {
                                                            if (_e1740_ < -64f) {
                                                                phi_2221_ = -64f;
                                                            } else {
                                                                if (_e1740_ > 64f) {
                                                                    phi_2220_ = 64f;
                                                                } else {
                                                                    if _e1750_ {
                                                                        phi_2214_ = true;
                                                                    } else {
                                                                        phi_2214_ = (_e1749_ == 0u);
                                                                    }
                                                                    let _e1755_ = phi_2214_;
                                                                    phi_2220_ = bitcast<f32>(select(_e1748_, 0u, _e1755_));
                                                                }
                                                                let _e1759_ = phi_2220_;
                                                                phi_2221_ = _e1759_;
                                                            }
                                                            let _e1761_ = phi_2221_;
                                                            phi_2222_ = _e1761_;
                                                        }
                                                        let _e1771_ = phi_2222_;
                                                        let _e1772_ = bitcast<u32>(_e1747_);
                                                        let _e1773_ = (_e1772_ & 2139095040u);
                                                        let _e1774_ = (_e1773_ == 2139095040u);
                                                        if _e1774_ {
                                                            if ((_e1772_ & 2147483647u) > 2139095040u) {
                                                                phi_2289_ = 0f;
                                                            } else {
                                                                if ((_e1772_ & 2147483648u) == 0u) {
                                                                    phi_2288_ = 64f;
                                                                } else {
                                                                    phi_2288_ = -64f;
                                                                }
                                                                let _e1791_ = phi_2288_;
                                                                phi_2289_ = _e1791_;
                                                            }
                                                            let _e1793_ = phi_2289_;
                                                            phi_2348_ = _e1793_;
                                                        } else {
                                                            if (_e1747_ < -64f) {
                                                                phi_2347_ = -64f;
                                                            } else {
                                                                if (_e1747_ > 64f) {
                                                                    phi_2346_ = 64f;
                                                                } else {
                                                                    if _e1774_ {
                                                                        phi_2340_ = true;
                                                                    } else {
                                                                        phi_2340_ = (_e1773_ == 0u);
                                                                    }
                                                                    let _e1779_ = phi_2340_;
                                                                    phi_2346_ = bitcast<f32>(select(_e1772_, 0u, _e1779_));
                                                                }
                                                                let _e1783_ = phi_2346_;
                                                                phi_2347_ = _e1783_;
                                                            }
                                                            let _e1785_ = phi_2347_;
                                                            phi_2348_ = _e1785_;
                                                        }
                                                        let _e1795_ = phi_2348_;
                                                        let _e1798_ = ((_e1622_ * _e1771_) + (_e1653_ * _e1795_));
                                                        let _e1800_ = select(-5f, _e1798_, (_e1798_ >= -5f));
                                                        let _e1802_ = select(5f, _e1800_, (_e1800_ <= 5f));
                                                        let _e1804_ = bitcast<u32>((_e1802_ + 12582912f));
                                                        let _e1808_ = (_e1802_ - f32((bitcast<i32>(_e1804_) - 1262485504i)));
                                                        let _e1824_ = (_e1560_ * (bitcast<f32>(((_e1804_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1808_)) * _e1808_)) * _e1808_)) * _e1808_)) * _e1808_))));
                                                        let _e1825_ = bitcast<u32>(_e1824_);
                                                        let _e1826_ = (_e1825_ & 2139095040u);
                                                        let _e1827_ = (_e1826_ == 2139095040u);
                                                        if _e1827_ {
                                                            if ((_e1825_ & 2147483647u) > 2139095040u) {
                                                                phi_2456_ = 0.00001f;
                                                            } else {
                                                                if ((_e1825_ & 2147483648u) == 0u) {
                                                                    phi_2455_ = 64f;
                                                                } else {
                                                                    phi_2455_ = 0.00001f;
                                                                }
                                                                let _e1844_ = phi_2455_;
                                                                phi_2456_ = _e1844_;
                                                            }
                                                            let _e1846_ = phi_2456_;
                                                            phi_2515_ = _e1846_;
                                                        } else {
                                                            if (_e1824_ < 0.00001f) {
                                                                phi_2514_ = 0.00001f;
                                                            } else {
                                                                if (_e1824_ > 64f) {
                                                                    phi_2513_ = 64f;
                                                                } else {
                                                                    if _e1827_ {
                                                                        phi_2507_ = true;
                                                                    } else {
                                                                        phi_2507_ = (_e1826_ == 0u);
                                                                    }
                                                                    let _e1832_ = phi_2507_;
                                                                    phi_2513_ = bitcast<f32>(select(_e1825_, 0u, _e1832_));
                                                                }
                                                                let _e1836_ = phi_2513_;
                                                                phi_2514_ = _e1836_;
                                                            }
                                                            let _e1838_ = phi_2514_;
                                                            phi_2515_ = _e1838_;
                                                        }
                                                        let _e1848_ = phi_2515_;
                                                        let _e1852_ = (_e1591_ + (_e1684_ * select(0f, _e1771_, (_e1771_ > 0f))));
                                                        let _e1853_ = bitcast<u32>(_e1852_);
                                                        let _e1854_ = (_e1853_ & 2139095040u);
                                                        let _e1855_ = (_e1854_ == 2139095040u);
                                                        if _e1855_ {
                                                            if ((_e1853_ & 2147483647u) > 2139095040u) {
                                                                phi_2592_ = 0f;
                                                            } else {
                                                                if ((_e1853_ & 2147483648u) == 0u) {
                                                                    phi_2591_ = 64f;
                                                                } else {
                                                                    phi_2591_ = 0f;
                                                                }
                                                                let _e1872_ = phi_2591_;
                                                                phi_2592_ = _e1872_;
                                                            }
                                                            let _e1874_ = phi_2592_;
                                                            phi_2651_ = _e1874_;
                                                        } else {
                                                            if (_e1852_ < 0f) {
                                                                phi_2650_ = 0f;
                                                            } else {
                                                                if (_e1852_ > 64f) {
                                                                    phi_2649_ = 64f;
                                                                } else {
                                                                    if _e1855_ {
                                                                        phi_2643_ = true;
                                                                    } else {
                                                                        phi_2643_ = (_e1854_ == 0u);
                                                                    }
                                                                    let _e1860_ = phi_2643_;
                                                                    phi_2649_ = bitcast<f32>(select(_e1853_, 0u, _e1860_));
                                                                }
                                                                let _e1864_ = phi_2649_;
                                                                phi_2650_ = _e1864_;
                                                            }
                                                            let _e1866_ = phi_2650_;
                                                            phi_2651_ = _e1866_;
                                                        }
                                                        let _e1876_ = phi_2651_;
                                                        let _e1879_ = (1f + (_e1848_ * (_e1848_ + _e1876_)));
                                                        let _e1882_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1879_)));
                                                        let _e1886_ = (_e1882_ + (_e1882_ * (1f - (_e1879_ * _e1882_))));
                                                        let _e1890_ = (_e1886_ + (_e1886_ * (1f - (_e1879_ * _e1886_))));
                                                        let _e1891_ = (_e1848_ * _e1890_);
                                                        let _e1892_ = (_e1848_ * _e1891_);
                                                        if _e1026_ {
                                                            let _e1893_ = (_e1891_ + _e1891_);
                                                            let _e1894_ = (_e1892_ + _e1892_);
                                                            phi_2681_ = type_23_(((_e1890_ + _e1890_) - 1f), -(_e1893_), _e1893_, (1f - _e1894_), (_e1893_ * _e1701_), (_e1894_ * _e1701_));
                                                        } else {
                                                            phi_2681_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1903_ = phi_2681_;
                                                        let _e1904_ = (_e111_ & 255u);
                                                        let _e1906_ = (_e1904_ >> bitcast<u32>(1i));
                                                        let _e1908_ = ((_e1904_ & 1u) != 0u);
                                                        if _e1908_ {
                                                        } else {
                                                            let _e1909_ = (_e1906_ & 127u);
                                                            if (_e1909_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1909_] = _e1903_.member;
                                                            let _e1914_ = (128u + _e1909_);
                                                            if (_e1914_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1914_] = _e1903_.member_1_;
                                                            let _e1918_ = (256u + _e1909_);
                                                            if (_e1918_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1918_] = _e1903_.member_2_;
                                                            let _e1922_ = (384u + _e1909_);
                                                            if (_e1922_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1922_] = _e1903_.member_3_;
                                                            let _e1926_ = (512u + _e1909_);
                                                            if (_e1926_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1926_] = _e1903_.member_4_;
                                                            let _e1930_ = (640u + _e1909_);
                                                            if (_e1930_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1930_] = _e1903_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        if _e1908_ {
                                                            let _e1933_ = (_e1906_ & 127u);
                                                            if (_e1933_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e1936_ = scan_scratch[_e1933_];
                                                            let _e1937_ = (128u + _e1933_);
                                                            if (_e1937_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e1940_ = scan_scratch[_e1937_];
                                                            let _e1941_ = (256u + _e1933_);
                                                            if (_e1941_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e1944_ = scan_scratch[_e1941_];
                                                            let _e1945_ = (384u + _e1933_);
                                                            if (_e1945_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e1948_ = scan_scratch[_e1945_];
                                                            let _e1949_ = (512u + _e1933_);
                                                            if (_e1949_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e1952_ = scan_scratch[_e1949_];
                                                            let _e1953_ = (640u + _e1933_);
                                                            if (_e1953_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e1956_ = scan_scratch[_e1953_];
                                                            phi_2827_ = type_23_(((_e1903_.member * _e1936_) + (_e1903_.member_1_ * _e1944_)), ((_e1903_.member * _e1940_) + (_e1903_.member_1_ * _e1948_)), ((_e1903_.member_2_ * _e1936_) + (_e1903_.member_3_ * _e1944_)), ((_e1903_.member_2_ * _e1940_) + (_e1903_.member_3_ * _e1948_)), (((_e1903_.member * _e1952_) + (_e1903_.member_1_ * _e1956_)) + _e1903_.member_4_), (((_e1903_.member_2_ * _e1952_) + (_e1903_.member_3_ * _e1956_)) + _e1903_.member_5_));
                                                            phi_2828_ = type_23_(_e1936_, _e1940_, _e1944_, _e1948_, _e1952_, _e1956_);
                                                        } else {
                                                            phi_2827_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            phi_2828_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1986_ = phi_2827_;
                                                        let _e1988_ = phi_2828_;
                                                        workgroupBarrier();
                                                        if _e1908_ {
                                                            let _e1989_ = (_e1906_ & 127u);
                                                            if (_e1989_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1989_] = _e1986_.member;
                                                            let _e1994_ = (128u + _e1989_);
                                                            if (_e1994_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1994_] = _e1986_.member_1_;
                                                            let _e1998_ = (256u + _e1989_);
                                                            if (_e1998_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1998_] = _e1986_.member_2_;
                                                            let _e2002_ = (384u + _e1989_);
                                                            if (_e2002_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2002_] = _e1986_.member_3_;
                                                            let _e2006_ = (512u + _e1989_);
                                                            if (_e2006_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2006_] = _e1986_.member_4_;
                                                            let _e2010_ = (640u + _e1989_);
                                                            if (_e2010_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2010_] = _e1986_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        let _e2013_ = (_e1904_ < 128u);
                                                        if _e2013_ {
                                                            let _e2014_ = (_e1904_ & 127u);
                                                            if (_e2014_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e2017_ = scan_scratch[_e2014_];
                                                            let _e2018_ = (128u + _e2014_);
                                                            if (_e2018_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e2021_ = scan_scratch[_e2018_];
                                                            let _e2022_ = (256u + _e2014_);
                                                            if (_e2022_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e2025_ = scan_scratch[_e2022_];
                                                            let _e2026_ = (384u + _e2014_);
                                                            if (_e2026_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e2029_ = scan_scratch[_e2026_];
                                                            let _e2030_ = (512u + _e2014_);
                                                            if (_e2030_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e2033_ = scan_scratch[_e2030_];
                                                            let _e2034_ = (640u + _e2014_);
                                                            if (_e2034_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e2037_ = scan_scratch[_e2034_];
                                                            phi_2934_ = type_23_(_e2017_, _e2021_, _e2025_, _e2029_, _e2033_, _e2037_);
                                                        } else {
                                                            phi_2934_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e2040_ = phi_2934_;
                                                        phi_2936_ = 1u;
                                                        phi_2939_ = _e2040_;
                                                        loop {
                                                            let _e2042_ = phi_2936_;
                                                            let _e2044_ = phi_2939_;
                                                            let _e2045_ = (_e2042_ < 128u);
                                                            if _e2045_ {
                                                                if _e2013_ {
                                                                    let _e2046_ = (_e1904_ >= _e2042_);
                                                                    if _e2046_ {
                                                                        let _e2048_ = ((_e1904_ - _e2042_) & 127u);
                                                                        if (_e2048_ < 1024u) {
                                                                        } else {
                                                                            phi_14324_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2051_ = scan_scratch[_e2048_];
                                                                        let _e2052_ = (128u + _e2048_);
                                                                        if (_e2052_ < 1024u) {
                                                                        } else {
                                                                            phi_14324_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2055_ = scan_scratch[_e2052_];
                                                                        let _e2056_ = (256u + _e2048_);
                                                                        if (_e2056_ < 1024u) {
                                                                        } else {
                                                                            phi_14324_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2059_ = scan_scratch[_e2056_];
                                                                        let _e2060_ = (384u + _e2048_);
                                                                        if (_e2060_ < 1024u) {
                                                                        } else {
                                                                            phi_14324_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2063_ = scan_scratch[_e2060_];
                                                                        let _e2064_ = (512u + _e2048_);
                                                                        if (_e2064_ < 1024u) {
                                                                        } else {
                                                                            phi_14324_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2067_ = scan_scratch[_e2064_];
                                                                        let _e2068_ = (640u + _e2048_);
                                                                        if (_e2068_ < 1024u) {
                                                                        } else {
                                                                            phi_14324_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2071_ = scan_scratch[_e2068_];
                                                                        phi_3039_ = type_23_(((_e2044_.member * _e2051_) + (_e2044_.member_1_ * _e2059_)), ((_e2044_.member * _e2055_) + (_e2044_.member_1_ * _e2063_)), ((_e2044_.member_2_ * _e2051_) + (_e2044_.member_3_ * _e2059_)), ((_e2044_.member_2_ * _e2055_) + (_e2044_.member_3_ * _e2063_)), (((_e2044_.member * _e2067_) + (_e2044_.member_1_ * _e2071_)) + _e2044_.member_4_), (((_e2044_.member_2_ * _e2067_) + (_e2044_.member_3_ * _e2071_)) + _e2044_.member_5_));
                                                                    } else {
                                                                        phi_3039_ = type_23_();
                                                                    }
                                                                    let _e2100_ = phi_3039_;
                                                                    phi_3041_ = _e2100_;
                                                                    phi_3042_ = select(true, false, _e2046_);
                                                                } else {
                                                                    phi_3041_ = type_23_();
                                                                    phi_3042_ = true;
                                                                }
                                                                let _e2103_ = phi_3041_;
                                                                let _e2105_ = phi_3042_;
                                                                if _e2105_ {
                                                                    phi_3046_ = _e2044_;
                                                                } else {
                                                                    phi_3046_ = _e2103_;
                                                                }
                                                                let _e2107_ = phi_3046_;
                                                                workgroupBarrier();
                                                                if _e2013_ {
                                                                    let _e2108_ = (_e1904_ & 127u);
                                                                    if (_e2108_ < 1024u) {
                                                                    } else {
                                                                        phi_14324_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2108_] = _e2107_.member;
                                                                    let _e2113_ = (128u + _e2108_);
                                                                    if (_e2113_ < 1024u) {
                                                                    } else {
                                                                        phi_14324_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2113_] = _e2107_.member_1_;
                                                                    let _e2117_ = (256u + _e2108_);
                                                                    if (_e2117_ < 1024u) {
                                                                    } else {
                                                                        phi_14324_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2117_] = _e2107_.member_2_;
                                                                    let _e2121_ = (384u + _e2108_);
                                                                    if (_e2121_ < 1024u) {
                                                                    } else {
                                                                        phi_14324_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2121_] = _e2107_.member_3_;
                                                                    let _e2125_ = (512u + _e2108_);
                                                                    if (_e2125_ < 1024u) {
                                                                    } else {
                                                                        phi_14324_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2125_] = _e2107_.member_4_;
                                                                    let _e2129_ = (640u + _e2108_);
                                                                    if (_e2129_ < 1024u) {
                                                                    } else {
                                                                        phi_14324_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2129_] = _e2107_.member_5_;
                                                                    phi_3099_ = _e2107_;
                                                                } else {
                                                                    phi_3099_ = _e2044_;
                                                                }
                                                                let _e2133_ = phi_3099_;
                                                                workgroupBarrier();
                                                                phi_2937_ = (_e2042_ << bitcast<u32>(1i));
                                                                phi_2940_ = _e2133_;
                                                            } else {
                                                                phi_2937_ = u32();
                                                                phi_2940_ = type_23_();
                                                            }
                                                            let _e2137_ = phi_2937_;
                                                            let _e2139_ = phi_2940_;
                                                            phi_2936_ = _e2137_;
                                                            phi_2939_ = _e2139_;
                                                            phi_14324_ = _e1525_;
                                                            if !(_e2045_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e2142_ = phi_14324_;
                                                        phi_14729_ = _e2142_;
                                                        if _e2142_ {
                                                            break;
                                                        }
                                                        let _e2143_ = (_e1906_ == 0u);
                                                        if _e2143_ {
                                                            phi_3163_ = array<f32, 2>(0f, 0f);
                                                        } else {
                                                            let _e2145_ = ((_e1906_ - 1u) & 127u);
                                                            if (_e2145_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            if ((128u + _e2145_) < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            if ((256u + _e2145_) < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            if ((384u + _e2145_) < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e2153_ = (512u + _e2145_);
                                                            if (_e2153_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e2156_ = scan_scratch[_e2153_];
                                                            let _e2157_ = (640u + _e2145_);
                                                            if (_e2157_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e2160_ = scan_scratch[_e2157_];
                                                            phi_3163_ = array<f32, 2>(_e2156_, _e2160_);
                                                        }
                                                        let _e2163_ = phi_3163_;
                                                        if _e1908_ {
                                                            phi_3186_ = array<f32, 2>((((_e1988_.member * _e2163_[0]) + (_e1988_.member_1_ * _e2163_[1])) + _e1988_.member_4_), (((_e1988_.member_2_ * _e2163_[0]) + (_e1988_.member_3_ * _e2163_[1])) + _e1988_.member_5_));
                                                        } else {
                                                            phi_3186_ = _e2163_;
                                                        }
                                                        let _e2182_ = phi_3186_;
                                                        let _e2184_ = scan_scratch[127];
                                                        let _e2186_ = scan_scratch[255];
                                                        let _e2188_ = scan_scratch[383];
                                                        let _e2190_ = scan_scratch[511];
                                                        let _e2192_ = scan_scratch[639];
                                                        let _e2194_ = scan_scratch[767];
                                                        workgroupBarrier();
                                                        let _e2195_ = (_e1032_ == 0u);
                                                        if _e2195_ {
                                                            phi_3245_ = 0u;
                                                        } else {
                                                            if (_e1032_ <= 256u) {
                                                                phi_3244_ = (_e1032_ - 1u);
                                                            } else {
                                                                phi_3244_ = 255u;
                                                            }
                                                            let _e2199_ = phi_3244_;
                                                            phi_3245_ = _e2199_;
                                                        }
                                                        let _e2201_ = phi_3245_;
                                                        if _e2195_ {
                                                            if (_e1904_ == 0u) {
                                                                scan_scratch[0] = 0f;
                                                                scan_scratch[1] = 0f;
                                                            }
                                                        } else {
                                                            if (_e1904_ == _e2201_) {
                                                                let _e2219_ = bitcast<u32>((((_e1903_.member * _e2182_[0]) + (_e1903_.member_1_ * _e2182_[1])) + _e1903_.member_4_));
                                                                let _e2220_ = (_e2219_ & 2139095040u);
                                                                if (_e2220_ == 2139095040u) {
                                                                    phi_3288_ = true;
                                                                } else {
                                                                    phi_3288_ = (_e2220_ == 0u);
                                                                }
                                                                let _e2224_ = phi_3288_;
                                                                scan_scratch[0] = bitcast<f32>(select(_e2219_, 0u, _e2224_));
                                                                let _e2228_ = bitcast<u32>((((_e1903_.member_2_ * _e2182_[0]) + (_e1903_.member_3_ * _e2182_[1])) + _e1903_.member_5_));
                                                                let _e2229_ = (_e2228_ & 2139095040u);
                                                                if (_e2229_ == 2139095040u) {
                                                                    phi_3305_ = true;
                                                                } else {
                                                                    phi_3305_ = (_e2229_ == 0u);
                                                                }
                                                                let _e2233_ = phi_3305_;
                                                                scan_scratch[1] = bitcast<f32>(select(_e2228_, 0u, _e2233_));
                                                            }
                                                        }
                                                        workgroupBarrier();
                                                        workgroupBarrier();
                                                        if _e136_ {
                                                            phi_14709_ = _e2142_;
                                                            phi_4562_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        } else {
                                                            switch bitcast<i32>(_e1529_) {
                                                                case 0: {
                                                                    phi_3330_ = _e1522_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3330_ = _e1522_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3330_ = _e1522_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3330_ = _e1522_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2246_ = phi_3330_;
                                                            switch bitcast<i32>(_e1529_) {
                                                                case 0: {
                                                                    phi_3341_ = _e1520_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3341_ = _e1520_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3341_ = _e1520_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3341_ = _e1520_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2253_ = phi_3341_;
                                                            let _e2254_ = bitcast<u32>(_e2246_);
                                                            let _e2255_ = (_e2254_ & 2139095040u);
                                                            let _e2256_ = (_e2255_ == 2139095040u);
                                                            if _e2256_ {
                                                                if ((_e2254_ & 2147483647u) > 2139095040u) {
                                                                    phi_3408_ = 0f;
                                                                } else {
                                                                    if ((_e2254_ & 2147483648u) == 0u) {
                                                                        phi_3407_ = 64f;
                                                                    } else {
                                                                        phi_3407_ = -64f;
                                                                    }
                                                                    let _e2273_ = phi_3407_;
                                                                    phi_3408_ = _e2273_;
                                                                }
                                                                let _e2275_ = phi_3408_;
                                                                phi_3467_ = _e2275_;
                                                            } else {
                                                                if (_e2246_ < -64f) {
                                                                    phi_3466_ = -64f;
                                                                } else {
                                                                    if (_e2246_ > 64f) {
                                                                        phi_3465_ = 64f;
                                                                    } else {
                                                                        if _e2256_ {
                                                                            phi_3459_ = true;
                                                                        } else {
                                                                            phi_3459_ = (_e2255_ == 0u);
                                                                        }
                                                                        let _e2261_ = phi_3459_;
                                                                        phi_3465_ = bitcast<f32>(select(_e2254_, 0u, _e2261_));
                                                                    }
                                                                    let _e2265_ = phi_3465_;
                                                                    phi_3466_ = _e2265_;
                                                                }
                                                                let _e2267_ = phi_3466_;
                                                                phi_3467_ = _e2267_;
                                                            }
                                                            let _e2277_ = phi_3467_;
                                                            let _e2278_ = bitcast<u32>(_e2253_);
                                                            let _e2279_ = (_e2278_ & 2139095040u);
                                                            let _e2280_ = (_e2279_ == 2139095040u);
                                                            if _e2280_ {
                                                                if ((_e2278_ & 2147483647u) > 2139095040u) {
                                                                    phi_3534_ = 0f;
                                                                } else {
                                                                    if ((_e2278_ & 2147483648u) == 0u) {
                                                                        phi_3533_ = 64f;
                                                                    } else {
                                                                        phi_3533_ = -64f;
                                                                    }
                                                                    let _e2297_ = phi_3533_;
                                                                    phi_3534_ = _e2297_;
                                                                }
                                                                let _e2299_ = phi_3534_;
                                                                phi_3593_ = _e2299_;
                                                            } else {
                                                                if (_e2253_ < -64f) {
                                                                    phi_3592_ = -64f;
                                                                } else {
                                                                    if (_e2253_ > 64f) {
                                                                        phi_3591_ = 64f;
                                                                    } else {
                                                                        if _e2280_ {
                                                                            phi_3585_ = true;
                                                                        } else {
                                                                            phi_3585_ = (_e2279_ == 0u);
                                                                        }
                                                                        let _e2285_ = phi_3585_;
                                                                        phi_3591_ = bitcast<f32>(select(_e2278_, 0u, _e2285_));
                                                                    }
                                                                    let _e2289_ = phi_3591_;
                                                                    phi_3592_ = _e2289_;
                                                                }
                                                                let _e2291_ = phi_3592_;
                                                                phi_3593_ = _e2291_;
                                                            }
                                                            let _e2301_ = phi_3593_;
                                                            let _e2304_ = ((_e1622_ * _e2277_) + (_e1653_ * _e2301_));
                                                            let _e2306_ = select(-5f, _e2304_, (_e2304_ >= -5f));
                                                            let _e2308_ = select(5f, _e2306_, (_e2306_ <= 5f));
                                                            let _e2310_ = bitcast<u32>((_e2308_ + 12582912f));
                                                            let _e2314_ = (_e2308_ - f32((bitcast<i32>(_e2310_) - 1262485504i)));
                                                            let _e2330_ = (_e1560_ * (bitcast<f32>(((_e2310_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e2314_)) * _e2314_)) * _e2314_)) * _e2314_)) * _e2314_))));
                                                            let _e2331_ = bitcast<u32>(_e2330_);
                                                            let _e2332_ = (_e2331_ & 2139095040u);
                                                            let _e2333_ = (_e2332_ == 2139095040u);
                                                            if _e2333_ {
                                                                if ((_e2331_ & 2147483647u) > 2139095040u) {
                                                                    phi_3701_ = 0.00001f;
                                                                } else {
                                                                    if ((_e2331_ & 2147483648u) == 0u) {
                                                                        phi_3700_ = 64f;
                                                                    } else {
                                                                        phi_3700_ = 0.00001f;
                                                                    }
                                                                    let _e2350_ = phi_3700_;
                                                                    phi_3701_ = _e2350_;
                                                                }
                                                                let _e2352_ = phi_3701_;
                                                                phi_3760_ = _e2352_;
                                                            } else {
                                                                if (_e2330_ < 0.00001f) {
                                                                    phi_3759_ = 0.00001f;
                                                                } else {
                                                                    if (_e2330_ > 64f) {
                                                                        phi_3758_ = 64f;
                                                                    } else {
                                                                        if _e2333_ {
                                                                            phi_3752_ = true;
                                                                        } else {
                                                                            phi_3752_ = (_e2332_ == 0u);
                                                                        }
                                                                        let _e2338_ = phi_3752_;
                                                                        phi_3758_ = bitcast<f32>(select(_e2331_, 0u, _e2338_));
                                                                    }
                                                                    let _e2342_ = phi_3758_;
                                                                    phi_3759_ = _e2342_;
                                                                }
                                                                let _e2344_ = phi_3759_;
                                                                phi_3760_ = _e2344_;
                                                            }
                                                            let _e2354_ = phi_3760_;
                                                            let _e2358_ = (_e1591_ + (_e1684_ * select(0f, _e2277_, (_e2277_ > 0f))));
                                                            let _e2359_ = bitcast<u32>(_e2358_);
                                                            let _e2360_ = (_e2359_ & 2139095040u);
                                                            let _e2361_ = (_e2360_ == 2139095040u);
                                                            if _e2361_ {
                                                                if ((_e2359_ & 2147483647u) > 2139095040u) {
                                                                    phi_3837_ = 0f;
                                                                } else {
                                                                    if ((_e2359_ & 2147483648u) == 0u) {
                                                                        phi_3836_ = 64f;
                                                                    } else {
                                                                        phi_3836_ = 0f;
                                                                    }
                                                                    let _e2378_ = phi_3836_;
                                                                    phi_3837_ = _e2378_;
                                                                }
                                                                let _e2380_ = phi_3837_;
                                                                phi_3896_ = _e2380_;
                                                            } else {
                                                                if (_e2358_ < 0f) {
                                                                    phi_3895_ = 0f;
                                                                } else {
                                                                    if (_e2358_ > 64f) {
                                                                        phi_3894_ = 64f;
                                                                    } else {
                                                                        if _e2361_ {
                                                                            phi_3888_ = true;
                                                                        } else {
                                                                            phi_3888_ = (_e2360_ == 0u);
                                                                        }
                                                                        let _e2366_ = phi_3888_;
                                                                        phi_3894_ = bitcast<f32>(select(_e2359_, 0u, _e2366_));
                                                                    }
                                                                    let _e2370_ = phi_3894_;
                                                                    phi_3895_ = _e2370_;
                                                                }
                                                                let _e2372_ = phi_3895_;
                                                                phi_3896_ = _e2372_;
                                                            }
                                                            let _e2382_ = phi_3896_;
                                                            let _e2385_ = (1f + (_e2354_ * (_e2354_ + _e2382_)));
                                                            let _e2388_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2385_)));
                                                            let _e2392_ = (_e2388_ + (_e2388_ * (1f - (_e2385_ * _e2388_))));
                                                            let _e2396_ = (_e2392_ + (_e2392_ * (1f - (_e2385_ * _e2392_))));
                                                            let _e2397_ = (_e2354_ * _e2396_);
                                                            let _e2398_ = (_e2354_ * _e2397_);
                                                            if _e1026_ {
                                                                let _e2399_ = (_e2397_ + _e2397_);
                                                                let _e2400_ = (_e2398_ + _e2398_);
                                                                phi_3926_ = type_23_(((_e2396_ + _e2396_) - 1f), -(_e2399_), _e2399_, (1f - _e2400_), (_e2399_ * _e1722_), (_e2400_ * _e1722_));
                                                            } else {
                                                                phi_3926_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e2409_ = phi_3926_;
                                                            if _e1908_ {
                                                            } else {
                                                                let _e2410_ = (_e1906_ & 127u);
                                                                if (_e2410_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2410_] = _e2409_.member;
                                                                let _e2415_ = (128u + _e2410_);
                                                                if (_e2415_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2415_] = _e2409_.member_1_;
                                                                let _e2419_ = (256u + _e2410_);
                                                                if (_e2419_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2419_] = _e2409_.member_2_;
                                                                let _e2423_ = (384u + _e2410_);
                                                                if (_e2423_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2423_] = _e2409_.member_3_;
                                                                let _e2427_ = (512u + _e2410_);
                                                                if (_e2427_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2427_] = _e2409_.member_4_;
                                                                let _e2431_ = (640u + _e2410_);
                                                                if (_e2431_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2431_] = _e2409_.member_5_;
                                                            }
                                                            workgroupBarrier();
                                                            if _e1908_ {
                                                                let _e2434_ = (_e1906_ & 127u);
                                                                if (_e2434_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2437_ = scan_scratch[_e2434_];
                                                                let _e2438_ = (128u + _e2434_);
                                                                if (_e2438_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2441_ = scan_scratch[_e2438_];
                                                                let _e2442_ = (256u + _e2434_);
                                                                if (_e2442_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2445_ = scan_scratch[_e2442_];
                                                                let _e2446_ = (384u + _e2434_);
                                                                if (_e2446_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2449_ = scan_scratch[_e2446_];
                                                                let _e2450_ = (512u + _e2434_);
                                                                if (_e2450_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2453_ = scan_scratch[_e2450_];
                                                                let _e2454_ = (640u + _e2434_);
                                                                if (_e2454_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2457_ = scan_scratch[_e2454_];
                                                                phi_4072_ = type_23_(((_e2409_.member * _e2437_) + (_e2409_.member_1_ * _e2445_)), ((_e2409_.member * _e2441_) + (_e2409_.member_1_ * _e2449_)), ((_e2409_.member_2_ * _e2437_) + (_e2409_.member_3_ * _e2445_)), ((_e2409_.member_2_ * _e2441_) + (_e2409_.member_3_ * _e2449_)), (((_e2409_.member * _e2453_) + (_e2409_.member_1_ * _e2457_)) + _e2409_.member_4_), (((_e2409_.member_2_ * _e2453_) + (_e2409_.member_3_ * _e2457_)) + _e2409_.member_5_));
                                                                phi_4073_ = type_23_(_e2437_, _e2441_, _e2445_, _e2449_, _e2453_, _e2457_);
                                                            } else {
                                                                phi_4072_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                phi_4073_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e2487_ = phi_4072_;
                                                            let _e2489_ = phi_4073_;
                                                            workgroupBarrier();
                                                            if _e1908_ {
                                                                let _e2490_ = (_e1906_ & 127u);
                                                                if (_e2490_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2490_] = _e2487_.member;
                                                                let _e2495_ = (128u + _e2490_);
                                                                if (_e2495_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2495_] = _e2487_.member_1_;
                                                                let _e2499_ = (256u + _e2490_);
                                                                if (_e2499_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2499_] = _e2487_.member_2_;
                                                                let _e2503_ = (384u + _e2490_);
                                                                if (_e2503_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2503_] = _e2487_.member_3_;
                                                                let _e2507_ = (512u + _e2490_);
                                                                if (_e2507_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2507_] = _e2487_.member_4_;
                                                                let _e2511_ = (640u + _e2490_);
                                                                if (_e2511_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2511_] = _e2487_.member_5_;
                                                            }
                                                            workgroupBarrier();
                                                            if _e2013_ {
                                                                let _e2514_ = (_e1904_ & 127u);
                                                                if (_e2514_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2517_ = scan_scratch[_e2514_];
                                                                let _e2518_ = (128u + _e2514_);
                                                                if (_e2518_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2521_ = scan_scratch[_e2518_];
                                                                let _e2522_ = (256u + _e2514_);
                                                                if (_e2522_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2525_ = scan_scratch[_e2522_];
                                                                let _e2526_ = (384u + _e2514_);
                                                                if (_e2526_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2529_ = scan_scratch[_e2526_];
                                                                let _e2530_ = (512u + _e2514_);
                                                                if (_e2530_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2533_ = scan_scratch[_e2530_];
                                                                let _e2534_ = (640u + _e2514_);
                                                                if (_e2534_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2537_ = scan_scratch[_e2534_];
                                                                phi_4179_ = type_23_(_e2517_, _e2521_, _e2525_, _e2529_, _e2533_, _e2537_);
                                                            } else {
                                                                phi_4179_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e2540_ = phi_4179_;
                                                            phi_4181_ = 1u;
                                                            phi_4184_ = _e2540_;
                                                            loop {
                                                                let _e2542_ = phi_4181_;
                                                                let _e2544_ = phi_4184_;
                                                                let _e2545_ = (_e2542_ < 128u);
                                                                if _e2545_ {
                                                                    if _e2013_ {
                                                                        let _e2546_ = (_e1904_ >= _e2542_);
                                                                        if _e2546_ {
                                                                            let _e2548_ = ((_e1904_ - _e2542_) & 127u);
                                                                            if (_e2548_ < 1024u) {
                                                                            } else {
                                                                                phi_14597_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2551_ = scan_scratch[_e2548_];
                                                                            let _e2552_ = (128u + _e2548_);
                                                                            if (_e2552_ < 1024u) {
                                                                            } else {
                                                                                phi_14597_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2555_ = scan_scratch[_e2552_];
                                                                            let _e2556_ = (256u + _e2548_);
                                                                            if (_e2556_ < 1024u) {
                                                                            } else {
                                                                                phi_14597_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2559_ = scan_scratch[_e2556_];
                                                                            let _e2560_ = (384u + _e2548_);
                                                                            if (_e2560_ < 1024u) {
                                                                            } else {
                                                                                phi_14597_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2563_ = scan_scratch[_e2560_];
                                                                            let _e2564_ = (512u + _e2548_);
                                                                            if (_e2564_ < 1024u) {
                                                                            } else {
                                                                                phi_14597_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2567_ = scan_scratch[_e2564_];
                                                                            let _e2568_ = (640u + _e2548_);
                                                                            if (_e2568_ < 1024u) {
                                                                            } else {
                                                                                phi_14597_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2571_ = scan_scratch[_e2568_];
                                                                            phi_4284_ = type_23_(((_e2544_.member * _e2551_) + (_e2544_.member_1_ * _e2559_)), ((_e2544_.member * _e2555_) + (_e2544_.member_1_ * _e2563_)), ((_e2544_.member_2_ * _e2551_) + (_e2544_.member_3_ * _e2559_)), ((_e2544_.member_2_ * _e2555_) + (_e2544_.member_3_ * _e2563_)), (((_e2544_.member * _e2567_) + (_e2544_.member_1_ * _e2571_)) + _e2544_.member_4_), (((_e2544_.member_2_ * _e2567_) + (_e2544_.member_3_ * _e2571_)) + _e2544_.member_5_));
                                                                        } else {
                                                                            phi_4284_ = type_23_();
                                                                        }
                                                                        let _e2600_ = phi_4284_;
                                                                        phi_4286_ = _e2600_;
                                                                        phi_4287_ = select(true, false, _e2546_);
                                                                    } else {
                                                                        phi_4286_ = type_23_();
                                                                        phi_4287_ = true;
                                                                    }
                                                                    let _e2603_ = phi_4286_;
                                                                    let _e2605_ = phi_4287_;
                                                                    if _e2605_ {
                                                                        phi_4291_ = _e2544_;
                                                                    } else {
                                                                        phi_4291_ = _e2603_;
                                                                    }
                                                                    let _e2607_ = phi_4291_;
                                                                    workgroupBarrier();
                                                                    if _e2013_ {
                                                                        let _e2608_ = (_e1904_ & 127u);
                                                                        if (_e2608_ < 1024u) {
                                                                        } else {
                                                                            phi_14597_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2608_] = _e2607_.member;
                                                                        let _e2613_ = (128u + _e2608_);
                                                                        if (_e2613_ < 1024u) {
                                                                        } else {
                                                                            phi_14597_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2613_] = _e2607_.member_1_;
                                                                        let _e2617_ = (256u + _e2608_);
                                                                        if (_e2617_ < 1024u) {
                                                                        } else {
                                                                            phi_14597_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2617_] = _e2607_.member_2_;
                                                                        let _e2621_ = (384u + _e2608_);
                                                                        if (_e2621_ < 1024u) {
                                                                        } else {
                                                                            phi_14597_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2621_] = _e2607_.member_3_;
                                                                        let _e2625_ = (512u + _e2608_);
                                                                        if (_e2625_ < 1024u) {
                                                                        } else {
                                                                            phi_14597_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2625_] = _e2607_.member_4_;
                                                                        let _e2629_ = (640u + _e2608_);
                                                                        if (_e2629_ < 1024u) {
                                                                        } else {
                                                                            phi_14597_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e2629_] = _e2607_.member_5_;
                                                                        phi_4344_ = _e2607_;
                                                                    } else {
                                                                        phi_4344_ = _e2544_;
                                                                    }
                                                                    let _e2633_ = phi_4344_;
                                                                    workgroupBarrier();
                                                                    phi_4182_ = (_e2542_ << bitcast<u32>(1i));
                                                                    phi_4185_ = _e2633_;
                                                                } else {
                                                                    phi_4182_ = u32();
                                                                    phi_4185_ = type_23_();
                                                                }
                                                                let _e2637_ = phi_4182_;
                                                                let _e2639_ = phi_4185_;
                                                                phi_4181_ = _e2637_;
                                                                phi_4184_ = _e2639_;
                                                                phi_14597_ = _e2142_;
                                                                if !(_e2545_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e2642_ = phi_14597_;
                                                            phi_14729_ = _e2642_;
                                                            if _e2642_ {
                                                                break;
                                                            }
                                                            if _e2143_ {
                                                                phi_4408_ = array<f32, 2>(0f, 0f);
                                                            } else {
                                                                let _e2644_ = ((_e1906_ - 1u) & 127u);
                                                                if (_e2644_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                if ((128u + _e2644_) < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                if ((256u + _e2644_) < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                if ((384u + _e2644_) < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2652_ = (512u + _e2644_);
                                                                if (_e2652_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2655_ = scan_scratch[_e2652_];
                                                                let _e2656_ = (640u + _e2644_);
                                                                if (_e2656_ < 1024u) {
                                                                } else {
                                                                    phi_14729_ = true;
                                                                    break;
                                                                }
                                                                let _e2659_ = scan_scratch[_e2656_];
                                                                phi_4408_ = array<f32, 2>(_e2655_, _e2659_);
                                                            }
                                                            let _e2662_ = phi_4408_;
                                                            if _e1908_ {
                                                                phi_4431_ = array<f32, 2>((((_e2489_.member * _e2662_[0]) + (_e2489_.member_1_ * _e2662_[1])) + _e2489_.member_4_), (((_e2489_.member_2_ * _e2662_[0]) + (_e2489_.member_3_ * _e2662_[1])) + _e2489_.member_5_));
                                                            } else {
                                                                phi_4431_ = _e2662_;
                                                            }
                                                            let _e2681_ = phi_4431_;
                                                            let _e2682_ = scan_scratch[127];
                                                            let _e2683_ = scan_scratch[255];
                                                            let _e2684_ = scan_scratch[383];
                                                            let _e2685_ = scan_scratch[511];
                                                            let _e2686_ = scan_scratch[639];
                                                            let _e2687_ = scan_scratch[767];
                                                            workgroupBarrier();
                                                            if _e2195_ {
                                                                phi_4491_ = 0u;
                                                            } else {
                                                                if (_e1032_ <= 256u) {
                                                                    phi_4490_ = (_e1032_ - 1u);
                                                                } else {
                                                                    phi_4490_ = 255u;
                                                                }
                                                                let _e2692_ = phi_4490_;
                                                                phi_4491_ = _e2692_;
                                                            }
                                                            let _e2694_ = phi_4491_;
                                                            if _e2195_ {
                                                                if (_e1904_ == 0u) {
                                                                    scan_scratch[0] = 0f;
                                                                    scan_scratch[1] = 0f;
                                                                }
                                                            } else {
                                                                if (_e1904_ == _e2694_) {
                                                                    let _e2712_ = bitcast<u32>((((_e2409_.member * _e2681_[0]) + (_e2409_.member_1_ * _e2681_[1])) + _e2409_.member_4_));
                                                                    let _e2713_ = (_e2712_ & 2139095040u);
                                                                    if (_e2713_ == 2139095040u) {
                                                                        phi_4534_ = true;
                                                                    } else {
                                                                        phi_4534_ = (_e2713_ == 0u);
                                                                    }
                                                                    let _e2717_ = phi_4534_;
                                                                    scan_scratch[0] = bitcast<f32>(select(_e2712_, 0u, _e2717_));
                                                                    let _e2721_ = bitcast<u32>((((_e2409_.member_2_ * _e2681_[0]) + (_e2409_.member_3_ * _e2681_[1])) + _e2409_.member_5_));
                                                                    let _e2722_ = (_e2721_ & 2139095040u);
                                                                    if (_e2722_ == 2139095040u) {
                                                                        phi_4551_ = true;
                                                                    } else {
                                                                        phi_4551_ = (_e2722_ == 0u);
                                                                    }
                                                                    let _e2726_ = phi_4551_;
                                                                    scan_scratch[1] = bitcast<f32>(select(_e2721_, 0u, _e2726_));
                                                                }
                                                            }
                                                            workgroupBarrier();
                                                            workgroupBarrier();
                                                            phi_14709_ = _e2642_;
                                                            phi_4562_ = type_23_(_e2682_, _e2683_, _e2684_, _e2685_, _e2686_, _e2687_);
                                                        }
                                                        let _e2734_ = phi_14709_;
                                                        let _e2736_ = phi_4562_;
                                                        phi_14708_ = _e2734_;
                                                        phi_4569_ = _e2194_;
                                                        phi_4570_ = _e2192_;
                                                        phi_4571_ = _e2190_;
                                                        phi_4572_ = _e2188_;
                                                        phi_4573_ = _e2186_;
                                                        phi_4574_ = _e2184_;
                                                        phi_4575_ = _e2736_.member_5_;
                                                        phi_4576_ = _e2736_.member_4_;
                                                        phi_4577_ = _e2736_.member_3_;
                                                        phi_4578_ = _e2736_.member_2_;
                                                        phi_4579_ = _e2736_.member_1_;
                                                        phi_4580_ = _e2736_.member;
                                                    }
                                                    let _e2744_ = phi_14708_;
                                                    let _e2746_ = phi_4569_;
                                                    let _e2748_ = phi_4570_;
                                                    let _e2750_ = phi_4571_;
                                                    let _e2752_ = phi_4572_;
                                                    let _e2754_ = phi_4573_;
                                                    let _e2756_ = phi_4574_;
                                                    let _e2758_ = phi_4575_;
                                                    let _e2760_ = phi_4576_;
                                                    let _e2762_ = phi_4577_;
                                                    let _e2764_ = phi_4578_;
                                                    let _e2766_ = phi_4579_;
                                                    let _e2768_ = phi_4580_;
                                                    phi_14707_ = _e2744_;
                                                    phi_4581_ = _e2746_;
                                                    phi_4582_ = _e2748_;
                                                    phi_4583_ = _e2750_;
                                                    phi_4584_ = _e2752_;
                                                    phi_4585_ = _e2754_;
                                                    phi_4586_ = _e2756_;
                                                    phi_4587_ = _e2758_;
                                                    phi_4588_ = _e2760_;
                                                    phi_4589_ = _e2762_;
                                                    phi_4590_ = _e2764_;
                                                    phi_4591_ = _e2766_;
                                                    phi_4592_ = _e2768_;
                                                    phi_4593_ = _e1733_;
                                                } else {
                                                    phi_14707_ = _e1525_;
                                                    phi_4581_ = f32();
                                                    phi_4582_ = f32();
                                                    phi_4583_ = f32();
                                                    phi_4584_ = f32();
                                                    phi_4585_ = f32();
                                                    phi_4586_ = f32();
                                                    phi_4587_ = f32();
                                                    phi_4588_ = f32();
                                                    phi_4589_ = f32();
                                                    phi_4590_ = f32();
                                                    phi_4591_ = f32();
                                                    phi_4592_ = f32();
                                                    phi_4593_ = true;
                                                }
                                                let _e2770_ = phi_14707_;
                                                let _e2772_ = phi_4581_;
                                                let _e2774_ = phi_4582_;
                                                let _e2776_ = phi_4583_;
                                                let _e2778_ = phi_4584_;
                                                let _e2780_ = phi_4585_;
                                                let _e2782_ = phi_4586_;
                                                let _e2784_ = phi_4587_;
                                                let _e2786_ = phi_4588_;
                                                let _e2788_ = phi_4589_;
                                                let _e2790_ = phi_4590_;
                                                let _e2792_ = phi_4591_;
                                                let _e2794_ = phi_4592_;
                                                let _e2796_ = phi_4593_;
                                                if _e2796_ {
                                                    let _e2799_ = (1f + (_e1560_ * (_e1560_ + _e1591_)));
                                                    let _e2802_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2799_)));
                                                    let _e2806_ = (_e2802_ + (_e2802_ * (1f - (_e2799_ * _e2802_))));
                                                    let _e2810_ = (_e2806_ + (_e2806_ * (1f - (_e2799_ * _e2806_))));
                                                    let _e2811_ = (_e1560_ * _e2810_);
                                                    let _e2812_ = (_e1560_ * _e2811_);
                                                    let _e2813_ = (_e2811_ + _e2811_);
                                                    let _e2814_ = (_e2812_ + _e2812_);
                                                    let _e2816_ = ((_e2810_ + _e2810_) - 1f);
                                                    let _e2817_ = -(_e2813_);
                                                    let _e2818_ = (1f - _e2814_);
                                                    phi_4620_ = 1f;
                                                    phi_4623_ = 0f;
                                                    phi_4625_ = 0f;
                                                    phi_4627_ = 1f;
                                                    phi_4629_ = _e1032_;
                                                    phi_4631_ = _e2818_;
                                                    phi_4633_ = _e2813_;
                                                    phi_4635_ = _e2817_;
                                                    phi_4637_ = _e2816_;
                                                    loop {
                                                        let _e2820_ = phi_4620_;
                                                        let _e2822_ = phi_4623_;
                                                        let _e2824_ = phi_4625_;
                                                        let _e2826_ = phi_4627_;
                                                        let _e2828_ = phi_4629_;
                                                        let _e2830_ = phi_4631_;
                                                        let _e2832_ = phi_4633_;
                                                        let _e2834_ = phi_4635_;
                                                        let _e2836_ = phi_4637_;
                                                        local_5_ = _e2820_;
                                                        local_6_ = _e2824_;
                                                        local_7_ = _e2822_;
                                                        local_8_ = _e2826_;
                                                        local_51_ = _e2820_;
                                                        local_52_ = _e2824_;
                                                        local_53_ = _e2822_;
                                                        local_54_ = _e2826_;
                                                        let _e2837_ = (_e2828_ > 0u);
                                                        if _e2837_ {
                                                            if ((_e2828_ & 1u) == 0u) {
                                                                phi_4662_ = _e2820_;
                                                                phi_4663_ = _e2822_;
                                                                phi_4664_ = _e2824_;
                                                                phi_4665_ = _e2826_;
                                                            } else {
                                                                phi_4662_ = ((_e2824_ * _e2834_) + (_e2820_ * _e2830_));
                                                                phi_4663_ = ((_e2826_ * _e2834_) + (_e2822_ * _e2830_));
                                                                phi_4664_ = ((_e2824_ * _e2836_) + (_e2820_ * _e2832_));
                                                                phi_4665_ = ((_e2826_ * _e2836_) + (_e2822_ * _e2832_));
                                                            }
                                                            let _e2853_ = phi_4662_;
                                                            let _e2855_ = phi_4663_;
                                                            let _e2857_ = phi_4664_;
                                                            let _e2859_ = phi_4665_;
                                                            let _e2861_ = (_e2828_ >> bitcast<u32>(1i));
                                                            if (_e2861_ > 0u) {
                                                                let _e2866_ = (_e2836_ + _e2830_);
                                                                phi_4683_ = ((_e2832_ * _e2834_) + (_e2830_ * _e2830_));
                                                                phi_4684_ = (_e2832_ * _e2866_);
                                                                phi_4685_ = (_e2834_ * _e2866_);
                                                                phi_4686_ = ((_e2836_ * _e2836_) + (_e2834_ * _e2832_));
                                                            } else {
                                                                phi_4683_ = _e2830_;
                                                                phi_4684_ = _e2832_;
                                                                phi_4685_ = _e2834_;
                                                                phi_4686_ = _e2836_;
                                                            }
                                                            let _e2873_ = phi_4683_;
                                                            let _e2875_ = phi_4684_;
                                                            let _e2877_ = phi_4685_;
                                                            let _e2879_ = phi_4686_;
                                                            phi_4621_ = _e2853_;
                                                            phi_4624_ = _e2855_;
                                                            phi_4626_ = _e2857_;
                                                            phi_4628_ = _e2859_;
                                                            phi_4630_ = _e2861_;
                                                            phi_4632_ = _e2873_;
                                                            phi_4634_ = _e2875_;
                                                            phi_4636_ = _e2877_;
                                                            phi_4638_ = _e2879_;
                                                        } else {
                                                            phi_4621_ = f32();
                                                            phi_4624_ = f32();
                                                            phi_4626_ = f32();
                                                            phi_4628_ = f32();
                                                            phi_4630_ = u32();
                                                            phi_4632_ = f32();
                                                            phi_4634_ = f32();
                                                            phi_4636_ = f32();
                                                            phi_4638_ = f32();
                                                        }
                                                        let _e2881_ = phi_4621_;
                                                        let _e2883_ = phi_4624_;
                                                        let _e2885_ = phi_4626_;
                                                        let _e2887_ = phi_4628_;
                                                        let _e2889_ = phi_4630_;
                                                        let _e2891_ = phi_4632_;
                                                        let _e2893_ = phi_4634_;
                                                        let _e2895_ = phi_4636_;
                                                        let _e2897_ = phi_4638_;
                                                        phi_4620_ = _e2881_;
                                                        phi_4623_ = _e2883_;
                                                        phi_4625_ = _e2885_;
                                                        phi_4627_ = _e2887_;
                                                        phi_4629_ = _e2889_;
                                                        phi_4631_ = _e2891_;
                                                        phi_4633_ = _e2893_;
                                                        phi_4635_ = _e2895_;
                                                        phi_4637_ = _e2897_;
                                                        if !(_e2837_) {
                                                            break;
                                                        }
                                                    }
                                                    if _e136_ {
                                                        let _e3088_ = (_e111_ & 255u);
                                                        if _e1026_ {
                                                            phi_4702_ = (_e2813_ * _e1701_);
                                                        } else {
                                                            phi_4702_ = 0f;
                                                        }
                                                        let _e3091_ = phi_4702_;
                                                        if _e1026_ {
                                                            phi_4707_ = (_e2814_ * _e1701_);
                                                        } else {
                                                            phi_4707_ = 0f;
                                                        }
                                                        let _e3094_ = phi_4707_;
                                                        let _e3096_ = (_e3088_ < 1024u);
                                                        if _e3096_ {
                                                        } else {
                                                            phi_14729_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e3088_] = _e3091_;
                                                        let _e3098_ = (256u + _e3088_);
                                                        let _e3099_ = (_e3098_ < 1024u);
                                                        if _e3099_ {
                                                        } else {
                                                            phi_14729_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e3098_] = _e3094_;
                                                        workgroupBarrier();
                                                        phi_4742_ = _e2818_;
                                                        phi_4745_ = _e2813_;
                                                        phi_4747_ = _e2817_;
                                                        phi_4749_ = _e2816_;
                                                        phi_4751_ = 1u;
                                                        phi_4753_ = _e3094_;
                                                        phi_4755_ = _e3091_;
                                                        loop {
                                                            let _e3102_ = phi_4742_;
                                                            let _e3104_ = phi_4745_;
                                                            let _e3106_ = phi_4747_;
                                                            let _e3108_ = phi_4749_;
                                                            let _e3110_ = phi_4751_;
                                                            let _e3112_ = phi_4753_;
                                                            let _e3114_ = phi_4755_;
                                                            let _e3115_ = (_e3110_ < 256u);
                                                            if _e3115_ {
                                                                if (_e3088_ >= _e3110_) {
                                                                    let _e3118_ = ((_e3088_ - _e3110_) & 255u);
                                                                    if (_e3118_ < 1024u) {
                                                                    } else {
                                                                        phi_14721_ = true;
                                                                        break;
                                                                    }
                                                                    let _e3121_ = scan_scratch[_e3118_];
                                                                    let _e3122_ = (256u + _e3118_);
                                                                    if (_e3122_ < 1024u) {
                                                                    } else {
                                                                        phi_14721_ = true;
                                                                        break;
                                                                    }
                                                                    let _e3125_ = scan_scratch[_e3122_];
                                                                    phi_4792_ = (((_e3104_ * _e3121_) + (_e3102_ * _e3125_)) + _e3112_);
                                                                    phi_4793_ = (((_e3108_ * _e3121_) + (_e3106_ * _e3125_)) + _e3114_);
                                                                } else {
                                                                    phi_4792_ = _e3112_;
                                                                    phi_4793_ = _e3114_;
                                                                }
                                                                let _e3135_ = phi_4792_;
                                                                let _e3137_ = phi_4793_;
                                                                workgroupBarrier();
                                                                if _e3096_ {
                                                                } else {
                                                                    phi_14721_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e3088_] = _e3137_;
                                                                if _e3099_ {
                                                                } else {
                                                                    phi_14721_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e3098_] = _e3135_;
                                                                let _e3141_ = (_e3108_ + _e3102_);
                                                                workgroupBarrier();
                                                                phi_4743_ = ((_e3104_ * _e3106_) + (_e3102_ * _e3102_));
                                                                phi_4746_ = (_e3104_ * _e3141_);
                                                                phi_4748_ = (_e3106_ * _e3141_);
                                                                phi_4750_ = ((_e3108_ * _e3108_) + (_e3106_ * _e3104_));
                                                                phi_4752_ = (_e3110_ << bitcast<u32>(1i));
                                                                phi_4754_ = _e3135_;
                                                                phi_4756_ = _e3137_;
                                                            } else {
                                                                phi_4743_ = f32();
                                                                phi_4746_ = f32();
                                                                phi_4748_ = f32();
                                                                phi_4750_ = f32();
                                                                phi_4752_ = u32();
                                                                phi_4754_ = f32();
                                                                phi_4756_ = f32();
                                                            }
                                                            let _e3150_ = phi_4743_;
                                                            let _e3152_ = phi_4746_;
                                                            let _e3154_ = phi_4748_;
                                                            let _e3156_ = phi_4750_;
                                                            let _e3158_ = phi_4752_;
                                                            let _e3160_ = phi_4754_;
                                                            let _e3162_ = phi_4756_;
                                                            phi_4742_ = _e3150_;
                                                            phi_4745_ = _e3152_;
                                                            phi_4747_ = _e3154_;
                                                            phi_4749_ = _e3156_;
                                                            phi_4751_ = _e3158_;
                                                            phi_4753_ = _e3160_;
                                                            phi_4755_ = _e3162_;
                                                            phi_14721_ = _e2770_;
                                                            if !(_e3115_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e3165_ = phi_14721_;
                                                        phi_14729_ = _e3165_;
                                                        if _e3165_ {
                                                            break;
                                                        }
                                                        if (_e3088_ == 0u) {
                                                        } else {
                                                            let _e3167_ = ((_e3088_ - 1u) & 255u);
                                                            if (_e3167_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            if ((256u + _e3167_) < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                        }
                                                        if (_e1032_ > 0u) {
                                                            if (_e1032_ <= 256u) {
                                                                phi_4850_ = (_e1032_ - 1u);
                                                            } else {
                                                                phi_4850_ = 255u;
                                                            }
                                                            let _e3175_ = phi_4850_;
                                                            if (_e3175_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e3178_ = scan_scratch[_e3175_];
                                                            let _e3179_ = bitcast<u32>(_e3178_);
                                                            let _e3180_ = (_e3179_ & 2139095040u);
                                                            if (_e3180_ == 2139095040u) {
                                                                phi_4868_ = true;
                                                            } else {
                                                                phi_4868_ = (_e3180_ == 0u);
                                                            }
                                                            let _e3184_ = phi_4868_;
                                                            let _e3187_ = (256u + _e3175_);
                                                            if (_e3187_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e3190_ = scan_scratch[_e3187_];
                                                            let _e3191_ = bitcast<u32>(_e3190_);
                                                            let _e3192_ = (_e3191_ & 2139095040u);
                                                            if (_e3192_ == 2139095040u) {
                                                                phi_4892_ = true;
                                                            } else {
                                                                phi_4892_ = (_e3192_ == 0u);
                                                            }
                                                            let _e3196_ = phi_4892_;
                                                            phi_4899_ = array<f32, 2>(bitcast<f32>(select(_e3179_, 0u, _e3184_)), bitcast<f32>(select(_e3191_, 0u, _e3196_)));
                                                        } else {
                                                            phi_4899_ = array<f32, 2>(0f, 0f);
                                                        }
                                                        let _e3201_ = phi_4899_;
                                                        workgroupBarrier();
                                                        phi_14737_ = _e3165_;
                                                        phi_5263_ = _e3201_[1];
                                                        phi_5264_ = _e3201_[0];
                                                        phi_5265_ = 0f;
                                                        phi_5266_ = 0f;
                                                    } else {
                                                        let _e2899_ = (_e111_ & 255u);
                                                        if _e1026_ {
                                                            phi_4915_ = (_e2813_ * _e1701_);
                                                        } else {
                                                            phi_4915_ = 0f;
                                                        }
                                                        let _e2902_ = phi_4915_;
                                                        if _e1026_ {
                                                            phi_4920_ = (_e2814_ * _e1701_);
                                                        } else {
                                                            phi_4920_ = 0f;
                                                        }
                                                        let _e2905_ = phi_4920_;
                                                        if _e1026_ {
                                                            phi_4925_ = (_e2813_ * _e1722_);
                                                        } else {
                                                            phi_4925_ = 0f;
                                                        }
                                                        let _e2908_ = phi_4925_;
                                                        if _e1026_ {
                                                            phi_4930_ = (_e2814_ * _e1722_);
                                                        } else {
                                                            phi_4930_ = 0f;
                                                        }
                                                        let _e2911_ = phi_4930_;
                                                        let _e2913_ = (_e2899_ < 1024u);
                                                        if _e2913_ {
                                                        } else {
                                                            phi_14729_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2899_] = _e2902_;
                                                        let _e2915_ = (256u + _e2899_);
                                                        let _e2916_ = (_e2915_ < 1024u);
                                                        if _e2916_ {
                                                        } else {
                                                            phi_14729_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2915_] = _e2905_;
                                                        let _e2918_ = (512u + _e2899_);
                                                        let _e2919_ = (_e2918_ < 1024u);
                                                        if _e2919_ {
                                                        } else {
                                                            phi_14729_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2918_] = _e2908_;
                                                        let _e2921_ = (768u + _e2899_);
                                                        let _e2922_ = (_e2921_ < 1024u);
                                                        if _e2922_ {
                                                        } else {
                                                            phi_14729_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2921_] = _e2911_;
                                                        workgroupBarrier();
                                                        phi_4991_ = _e2818_;
                                                        phi_4994_ = _e2813_;
                                                        phi_4996_ = _e2817_;
                                                        phi_4998_ = _e2816_;
                                                        phi_5000_ = 1u;
                                                        phi_5002_ = _e2911_;
                                                        phi_5004_ = _e2908_;
                                                        phi_5006_ = _e2905_;
                                                        phi_5008_ = _e2902_;
                                                        loop {
                                                            let _e2925_ = phi_4991_;
                                                            let _e2927_ = phi_4994_;
                                                            let _e2929_ = phi_4996_;
                                                            let _e2931_ = phi_4998_;
                                                            let _e2933_ = phi_5000_;
                                                            let _e2935_ = phi_5002_;
                                                            let _e2937_ = phi_5004_;
                                                            let _e2939_ = phi_5006_;
                                                            let _e2941_ = phi_5008_;
                                                            let _e2942_ = (_e2933_ < 256u);
                                                            if _e2942_ {
                                                                if (_e2899_ >= _e2933_) {
                                                                    let _e2945_ = ((_e2899_ - _e2933_) & 255u);
                                                                    if (_e2945_ < 1024u) {
                                                                    } else {
                                                                        phi_14693_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2948_ = scan_scratch[_e2945_];
                                                                    let _e2949_ = (256u + _e2945_);
                                                                    if (_e2949_ < 1024u) {
                                                                    } else {
                                                                        phi_14693_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2952_ = scan_scratch[_e2949_];
                                                                    let _e2953_ = (512u + _e2945_);
                                                                    if (_e2953_ < 1024u) {
                                                                    } else {
                                                                        phi_14693_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2956_ = scan_scratch[_e2953_];
                                                                    let _e2957_ = (768u + _e2945_);
                                                                    if (_e2957_ < 1024u) {
                                                                    } else {
                                                                        phi_14693_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2960_ = scan_scratch[_e2957_];
                                                                    phi_5069_ = (((_e2927_ * _e2956_) + (_e2925_ * _e2960_)) + _e2935_);
                                                                    phi_5070_ = (((_e2931_ * _e2956_) + (_e2929_ * _e2960_)) + _e2937_);
                                                                    phi_5071_ = (((_e2927_ * _e2948_) + (_e2925_ * _e2952_)) + _e2939_);
                                                                    phi_5072_ = (((_e2931_ * _e2948_) + (_e2929_ * _e2952_)) + _e2941_);
                                                                } else {
                                                                    phi_5069_ = _e2935_;
                                                                    phi_5070_ = _e2937_;
                                                                    phi_5071_ = _e2939_;
                                                                    phi_5072_ = _e2941_;
                                                                }
                                                                let _e2978_ = phi_5069_;
                                                                let _e2980_ = phi_5070_;
                                                                let _e2982_ = phi_5071_;
                                                                let _e2984_ = phi_5072_;
                                                                workgroupBarrier();
                                                                if _e2913_ {
                                                                } else {
                                                                    phi_14693_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2899_] = _e2984_;
                                                                if _e2916_ {
                                                                } else {
                                                                    phi_14693_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2915_] = _e2982_;
                                                                if _e2919_ {
                                                                } else {
                                                                    phi_14693_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2918_] = _e2980_;
                                                                if _e2922_ {
                                                                } else {
                                                                    phi_14693_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e2921_] = _e2978_;
                                                                let _e2988_ = (_e2931_ + _e2925_);
                                                                workgroupBarrier();
                                                                phi_4992_ = ((_e2927_ * _e2929_) + (_e2925_ * _e2925_));
                                                                phi_4995_ = (_e2927_ * _e2988_);
                                                                phi_4997_ = (_e2929_ * _e2988_);
                                                                phi_4999_ = ((_e2931_ * _e2931_) + (_e2929_ * _e2927_));
                                                                phi_5001_ = (_e2933_ << bitcast<u32>(1i));
                                                                phi_5003_ = _e2978_;
                                                                phi_5005_ = _e2980_;
                                                                phi_5007_ = _e2982_;
                                                                phi_5009_ = _e2984_;
                                                            } else {
                                                                phi_4992_ = f32();
                                                                phi_4995_ = f32();
                                                                phi_4997_ = f32();
                                                                phi_4999_ = f32();
                                                                phi_5001_ = u32();
                                                                phi_5003_ = f32();
                                                                phi_5005_ = f32();
                                                                phi_5007_ = f32();
                                                                phi_5009_ = f32();
                                                            }
                                                            let _e2997_ = phi_4992_;
                                                            let _e2999_ = phi_4995_;
                                                            let _e3001_ = phi_4997_;
                                                            let _e3003_ = phi_4999_;
                                                            let _e3005_ = phi_5001_;
                                                            let _e3007_ = phi_5003_;
                                                            let _e3009_ = phi_5005_;
                                                            let _e3011_ = phi_5007_;
                                                            let _e3013_ = phi_5009_;
                                                            phi_4991_ = _e2997_;
                                                            phi_4994_ = _e2999_;
                                                            phi_4996_ = _e3001_;
                                                            phi_4998_ = _e3003_;
                                                            phi_5000_ = _e3005_;
                                                            phi_5002_ = _e3007_;
                                                            phi_5004_ = _e3009_;
                                                            phi_5006_ = _e3011_;
                                                            phi_5008_ = _e3013_;
                                                            phi_14693_ = _e2770_;
                                                            if !(_e2942_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e3016_ = phi_14693_;
                                                        phi_14729_ = _e3016_;
                                                        if _e3016_ {
                                                            break;
                                                        }
                                                        if (_e2899_ == 0u) {
                                                        } else {
                                                            let _e3018_ = ((_e2899_ - 1u) & 255u);
                                                            if (_e3018_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            if ((256u + _e3018_) < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            if ((512u + _e3018_) < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            if ((768u + _e3018_) < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                        }
                                                        if (_e1032_ > 0u) {
                                                            if (_e1032_ <= 256u) {
                                                                phi_5159_ = (_e1032_ - 1u);
                                                            } else {
                                                                phi_5159_ = 255u;
                                                            }
                                                            let _e3030_ = phi_5159_;
                                                            if (_e3030_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e3033_ = scan_scratch[_e3030_];
                                                            let _e3034_ = bitcast<u32>(_e3033_);
                                                            let _e3035_ = (_e3034_ & 2139095040u);
                                                            if (_e3035_ == 2139095040u) {
                                                                phi_5177_ = true;
                                                            } else {
                                                                phi_5177_ = (_e3035_ == 0u);
                                                            }
                                                            let _e3039_ = phi_5177_;
                                                            let _e3042_ = (256u + _e3030_);
                                                            if (_e3042_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e3045_ = scan_scratch[_e3042_];
                                                            let _e3046_ = bitcast<u32>(_e3045_);
                                                            let _e3047_ = (_e3046_ & 2139095040u);
                                                            if (_e3047_ == 2139095040u) {
                                                                phi_5201_ = true;
                                                            } else {
                                                                phi_5201_ = (_e3047_ == 0u);
                                                            }
                                                            let _e3051_ = phi_5201_;
                                                            let _e3055_ = (512u + _e3030_);
                                                            if (_e3055_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e3058_ = scan_scratch[_e3055_];
                                                            let _e3059_ = bitcast<u32>(_e3058_);
                                                            let _e3060_ = (_e3059_ & 2139095040u);
                                                            if (_e3060_ == 2139095040u) {
                                                                phi_5226_ = true;
                                                            } else {
                                                                phi_5226_ = (_e3060_ == 0u);
                                                            }
                                                            let _e3064_ = phi_5226_;
                                                            let _e3067_ = (768u + _e3030_);
                                                            if (_e3067_ < 1024u) {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            let _e3070_ = scan_scratch[_e3067_];
                                                            let _e3071_ = bitcast<u32>(_e3070_);
                                                            let _e3072_ = (_e3071_ & 2139095040u);
                                                            if (_e3072_ == 2139095040u) {
                                                                phi_5250_ = true;
                                                            } else {
                                                                phi_5250_ = (_e3072_ == 0u);
                                                            }
                                                            let _e3076_ = phi_5250_;
                                                            phi_5257_ = array<f32, 2>(bitcast<f32>(select(_e3059_, 0u, _e3064_)), bitcast<f32>(select(_e3071_, 0u, _e3076_)));
                                                            phi_5258_ = array<f32, 2>(bitcast<f32>(select(_e3034_, 0u, _e3039_)), bitcast<f32>(select(_e3046_, 0u, _e3051_)));
                                                        } else {
                                                            phi_5257_ = array<f32, 2>(0f, 0f);
                                                            phi_5258_ = array<f32, 2>(0f, 0f);
                                                        }
                                                        let _e3081_ = phi_5257_;
                                                        let _e3083_ = phi_5258_;
                                                        workgroupBarrier();
                                                        phi_14737_ = _e3016_;
                                                        phi_5263_ = _e3083_[1];
                                                        phi_5264_ = _e3083_[0];
                                                        phi_5265_ = _e3081_[1];
                                                        phi_5266_ = _e3081_[0];
                                                    }
                                                    let _e3205_ = phi_14737_;
                                                    let _e3207_ = phi_5263_;
                                                    let _e3209_ = phi_5264_;
                                                    let _e3211_ = phi_5265_;
                                                    let _e3213_ = phi_5266_;
                                                    let _e3215_ = local_5_;
                                                    let _e3218_ = local_6_;
                                                    let _e3221_ = local_7_;
                                                    let _e3224_ = local_8_;
                                                    phi_14736_ = _e3205_;
                                                    phi_5271_ = _e3207_;
                                                    phi_5272_ = _e3209_;
                                                    let _e7984_ = local_51_;
                                                    phi_5273_ = _e7984_;
                                                    let _e7987_ = local_52_;
                                                    phi_5274_ = _e7987_;
                                                    let _e7990_ = local_53_;
                                                    phi_5275_ = _e7990_;
                                                    let _e7993_ = local_54_;
                                                    phi_5276_ = _e7993_;
                                                    phi_5277_ = _e3211_;
                                                    phi_5278_ = _e3213_;
                                                    phi_5279_ = select(_e3215_, 1f, _e136_);
                                                    phi_5280_ = select(_e3218_, 0f, _e136_);
                                                    phi_5281_ = select(_e3221_, 0f, _e136_);
                                                    phi_5282_ = select(_e3224_, 1f, _e136_);
                                                } else {
                                                    phi_14736_ = _e2770_;
                                                    phi_5271_ = _e2772_;
                                                    phi_5272_ = _e2774_;
                                                    phi_5273_ = _e2776_;
                                                    phi_5274_ = _e2778_;
                                                    phi_5275_ = _e2780_;
                                                    phi_5276_ = _e2782_;
                                                    phi_5277_ = _e2784_;
                                                    phi_5278_ = _e2786_;
                                                    phi_5279_ = _e2788_;
                                                    phi_5280_ = _e2790_;
                                                    phi_5281_ = _e2792_;
                                                    phi_5282_ = _e2794_;
                                                }
                                                let _e3227_ = phi_14736_;
                                                let _e3229_ = phi_5271_;
                                                let _e3231_ = phi_5272_;
                                                let _e3233_ = phi_5273_;
                                                let _e3235_ = phi_5274_;
                                                let _e3237_ = phi_5275_;
                                                let _e3239_ = phi_5276_;
                                                let _e3241_ = phi_5277_;
                                                let _e3243_ = phi_5278_;
                                                let _e3245_ = phi_5279_;
                                                let _e3247_ = phi_5280_;
                                                let _e3249_ = phi_5281_;
                                                let _e3251_ = phi_5282_;
                                                if (_e111_ == 0u) {
                                                    let _e3256_ = ((_e1033_ * _e1023_) + (_e1019_ * select(16u, 8u, _e136_)));
                                                    let _e3258_ = (_e3256_ + (_e1527_ * 2u));
                                                    let _e3260_ = (_e3258_ < _e107_);
                                                    if _e3260_ {
                                                        if _e3260_ {
                                                        } else {
                                                            phi_14729_ = true;
                                                            break;
                                                        }
                                                        outputs.member[_e3258_] = vec4<f32>(_e3239_, _e3237_, _e3235_, _e3233_);
                                                    }
                                                    let _e3263_ = (_e3258_ + 1u);
                                                    let _e3265_ = (_e3263_ < _e107_);
                                                    if _e3265_ {
                                                        if _e3265_ {
                                                        } else {
                                                            phi_14729_ = true;
                                                            break;
                                                        }
                                                        outputs.member[_e3263_] = vec4<f32>(_e3231_, _e3229_, 0f, 0f);
                                                    }
                                                    if _e136_ {
                                                    } else {
                                                        let _e3270_ = (_e3256_ + ((4u + _e1527_) * 2u));
                                                        let _e3272_ = (_e3270_ < _e107_);
                                                        if _e3272_ {
                                                            if _e3272_ {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            outputs.member[_e3270_] = vec4<f32>(_e3251_, _e3249_, _e3247_, _e3245_);
                                                        }
                                                        let _e3275_ = (_e3270_ + 1u);
                                                        let _e3277_ = (_e3275_ < _e107_);
                                                        if _e3277_ {
                                                            if _e3277_ {
                                                            } else {
                                                                phi_14729_ = true;
                                                                break;
                                                            }
                                                            outputs.member[_e3275_] = vec4<f32>(_e3243_, _e3241_, 0f, 0f);
                                                        }
                                                    }
                                                }
                                                phi_14730_ = _e3227_;
                                                phi_1291_ = (_e1527_ + 1u);
                                            } else {
                                                phi_14730_ = _e1525_;
                                                phi_1291_ = u32();
                                            }
                                            let _e3282_ = phi_14730_;
                                            let _e3284_ = phi_1291_;
                                            phi_14392_ = _e3282_;
                                            phi_1290_ = _e3284_;
                                            phi_14729_ = _e3282_;
                                            if !(_e1528_) {
                                                break;
                                            }
                                        }
                                        let _e3287_ = phi_14729_;
                                        if _e3287_ {
                                            break;
                                        }
                                        phi_14889_ = _e3287_;
                                    } else {
                                        phi_14889_ = false;
                                    }
                                    let _e3289_ = phi_14889_;
                                    phi_14888_ = _e3289_;
                                    phi_6696_ = true;
                                } else {
                                    let _e290_ = (_e288_ == 1u);
                                    if _e290_ {
                                        if (_e145_ == 2u) {
                                            phi_5379_ = _e148_;
                                        } else {
                                            phi_5379_ = _e146_;
                                        }
                                        let _e293_ = phi_5379_;
                                        let _e296_ = ((_e125_ + 3u) >> bitcast<u32>(2i));
                                        let _e297_ = (_e285_ < _e105_);
                                        if _e297_ {
                                            if _e297_ {
                                            } else {
                                                break;
                                            }
                                            let _e300_ = tile_checkpoints.member[_e285_];
                                            phi_5397_ = _e300_;
                                        } else {
                                            phi_5397_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e302_ = phi_5397_;
                                        let _e303_ = (_e285_ + 1u);
                                        let _e304_ = (_e303_ < _e105_);
                                        if _e304_ {
                                            if _e304_ {
                                            } else {
                                                break;
                                            }
                                            let _e307_ = tile_checkpoints.member[_e303_];
                                            phi_5410_ = _e307_;
                                        } else {
                                            phi_5410_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e309_ = phi_5410_;
                                        if _e136_ {
                                            phi_5427_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        } else {
                                            let _e310_ = (_e285_ + 2u);
                                            let _e311_ = (_e310_ < _e105_);
                                            if _e311_ {
                                                if _e311_ {
                                                } else {
                                                    break;
                                                }
                                                let _e314_ = tile_checkpoints.member[_e310_];
                                                phi_5426_ = _e314_;
                                            } else {
                                                phi_5426_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e316_ = phi_5426_;
                                            phi_5427_ = _e316_;
                                        }
                                        let _e318_ = phi_5427_;
                                        if _e136_ {
                                            phi_5444_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        } else {
                                            let _e319_ = (_e285_ + 3u);
                                            let _e320_ = (_e319_ < _e105_);
                                            if _e320_ {
                                                if _e320_ {
                                                } else {
                                                    break;
                                                }
                                                let _e323_ = tile_checkpoints.member[_e319_];
                                                phi_5443_ = _e323_;
                                            } else {
                                                phi_5443_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e325_ = phi_5443_;
                                            phi_5444_ = _e325_;
                                        }
                                        let _e327_ = phi_5444_;
                                        local[0] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local[1] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local[2] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local[3] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_1_[0] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_1_[1] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_1_[2] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_1_[3] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_2_[0] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_2_[1] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_2_[2] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_2_[3] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_3_[0] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_3_[1] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_3_[2] = vec4<f32>(0f, 0f, 0f, 0f);
                                        local_3_[3] = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_14232_ = false;
                                        phi_5462_ = 0u;
                                        loop {
                                            let _e345_ = phi_14232_;
                                            let _e347_ = phi_5462_;
                                            let _e348_ = (_e347_ < _e146_);
                                            if _e348_ {
                                                phi_14231_ = _e345_;
                                                phi_5472_ = 0u;
                                                loop {
                                                    let _e350_ = phi_14231_;
                                                    let _e352_ = phi_5472_;
                                                    let _e353_ = (_e352_ < 4u);
                                                    if _e353_ {
                                                        local_4_[0] = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        local_4_[1] = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        local_4_[2] = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        local_4_[3] = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        phi_5515_ = 0u;
                                                        loop {
                                                            let _e359_ = phi_5515_;
                                                            let _e360_ = (_e359_ < 4u);
                                                            if _e360_ {
                                                                let _e362_ = ((_e111_ * 4u) + _e359_);
                                                                if (_e362_ < _e125_) {
                                                                    let _e372_ = ((((_e131_ * _e122_) * _e293_) + (_e362_ * select(16u, 8u, _e136_))) + (((_e347_ * 4u) + _e352_) * 2u));
                                                                    let _e373_ = (_e372_ < _e107_);
                                                                    if _e373_ {
                                                                        if _e373_ {
                                                                        } else {
                                                                            phi_14224_ = true;
                                                                            break;
                                                                        }
                                                                        let _e376_ = outputs.member[_e372_];
                                                                        phi_5553_ = _e376_;
                                                                    } else {
                                                                        phi_5553_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e378_ = phi_5553_;
                                                                    let _e379_ = (_e372_ + 1u);
                                                                    let _e380_ = (_e379_ < _e107_);
                                                                    if _e380_ {
                                                                        if _e380_ {
                                                                        } else {
                                                                            phi_14224_ = true;
                                                                            break;
                                                                        }
                                                                        let _e383_ = outputs.member[_e379_];
                                                                        phi_5566_ = _e383_;
                                                                    } else {
                                                                        phi_5566_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e385_ = phi_5566_;
                                                                    if _e360_ {
                                                                    } else {
                                                                        phi_14224_ = true;
                                                                        break;
                                                                    }
                                                                    local_4_[_e359_] = type_23_(_e378_.x, _e378_.y, _e378_.z, _e378_.w, _e385_.x, _e385_.y);
                                                                }
                                                                phi_5516_ = (_e359_ + 1u);
                                                            } else {
                                                                phi_5516_ = u32();
                                                            }
                                                            let _e396_ = phi_5516_;
                                                            phi_5515_ = _e396_;
                                                            phi_14224_ = _e350_;
                                                            if !(_e360_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e399_ = phi_14224_;
                                                        phi_14309_ = _e399_;
                                                        if _e399_ {
                                                            break;
                                                        }
                                                        let _e400_ = local_4_[0];
                                                        let _e407_ = local_4_[1];
                                                        let _e416_ = ((_e407_.member * _e400_.member) + (_e407_.member_1_ * _e400_.member_2_));
                                                        let _e419_ = ((_e407_.member * _e400_.member_1_) + (_e407_.member_1_ * _e400_.member_3_));
                                                        let _e422_ = ((_e407_.member_2_ * _e400_.member) + (_e407_.member_3_ * _e400_.member_2_));
                                                        let _e425_ = ((_e407_.member_2_ * _e400_.member_1_) + (_e407_.member_3_ * _e400_.member_3_));
                                                        let _e429_ = (((_e407_.member * _e400_.member_4_) + (_e407_.member_1_ * _e400_.member_5_)) + _e407_.member_4_);
                                                        let _e433_ = (((_e407_.member_2_ * _e400_.member_4_) + (_e407_.member_3_ * _e400_.member_5_)) + _e407_.member_5_);
                                                        let _e434_ = local_4_[2];
                                                        let _e441_ = local_4_[3];
                                                        let _e450_ = ((_e441_.member * _e434_.member) + (_e441_.member_1_ * _e434_.member_2_));
                                                        let _e453_ = ((_e441_.member * _e434_.member_1_) + (_e441_.member_1_ * _e434_.member_3_));
                                                        let _e456_ = ((_e441_.member_2_ * _e434_.member) + (_e441_.member_3_ * _e434_.member_2_));
                                                        let _e459_ = ((_e441_.member_2_ * _e434_.member_1_) + (_e441_.member_3_ * _e434_.member_3_));
                                                        let _e470_ = ((_e450_ * _e416_) + (_e453_ * _e422_));
                                                        let _e473_ = ((_e450_ * _e419_) + (_e453_ * _e425_));
                                                        let _e476_ = ((_e456_ * _e416_) + (_e459_ * _e422_));
                                                        let _e479_ = ((_e456_ * _e419_) + (_e459_ * _e425_));
                                                        let _e483_ = (((_e450_ * _e429_) + (_e453_ * _e433_)) + (((_e441_.member * _e434_.member_4_) + (_e441_.member_1_ * _e434_.member_5_)) + _e441_.member_4_));
                                                        let _e487_ = (((_e456_ * _e429_) + (_e459_ * _e433_)) + (((_e441_.member_2_ * _e434_.member_4_) + (_e441_.member_3_ * _e434_.member_5_)) + _e441_.member_5_));
                                                        let _e488_ = (_e347_ == 0u);
                                                        if _e488_ {
                                                            let _e505_ = (_e352_ & 3u);
                                                            switch bitcast<i32>(_e505_) {
                                                                case 0: {
                                                                    phi_5750_ = _e302_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5750_ = _e302_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5750_ = _e302_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5750_ = _e302_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e512_ = phi_5750_;
                                                            switch bitcast<i32>(_e505_) {
                                                                case 0: {
                                                                    phi_5761_ = _e309_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5761_ = _e309_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5761_ = _e309_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5761_ = _e309_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e519_ = phi_5761_;
                                                            phi_5786_ = array<f32, 2>(_e512_, _e519_);
                                                        } else {
                                                            let _e489_ = (_e352_ & 3u);
                                                            switch bitcast<i32>(_e489_) {
                                                                case 0: {
                                                                    phi_5773_ = _e318_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5773_ = _e318_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5773_ = _e318_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5773_ = _e318_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e496_ = phi_5773_;
                                                            switch bitcast<i32>(_e489_) {
                                                                case 0: {
                                                                    phi_5784_ = _e327_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5784_ = _e327_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5784_ = _e327_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5784_ = _e327_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e503_ = phi_5784_;
                                                            phi_5786_ = array<f32, 2>(_e496_, _e503_);
                                                        }
                                                        let _e522_ = phi_5786_;
                                                        let _e523_ = (_e111_ & 255u);
                                                        let _e525_ = (_e523_ >> bitcast<u32>(1i));
                                                        let _e527_ = ((_e523_ & 1u) != 0u);
                                                        if _e527_ {
                                                        } else {
                                                            let _e528_ = (_e525_ & 127u);
                                                            if (_e528_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e528_] = _e470_;
                                                            let _e531_ = (128u + _e528_);
                                                            if (_e531_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e531_] = _e473_;
                                                            let _e534_ = (256u + _e528_);
                                                            if (_e534_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e534_] = _e476_;
                                                            let _e537_ = (384u + _e528_);
                                                            if (_e537_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e537_] = _e479_;
                                                            let _e540_ = (512u + _e528_);
                                                            if (_e540_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e540_] = _e483_;
                                                            let _e543_ = (640u + _e528_);
                                                            if (_e543_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e543_] = _e487_;
                                                        }
                                                        workgroupBarrier();
                                                        if _e527_ {
                                                            let _e546_ = (_e525_ & 127u);
                                                            if (_e546_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e549_ = scan_scratch[_e546_];
                                                            let _e550_ = (128u + _e546_);
                                                            if (_e550_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e553_ = scan_scratch[_e550_];
                                                            let _e554_ = (256u + _e546_);
                                                            if (_e554_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e557_ = scan_scratch[_e554_];
                                                            let _e558_ = (384u + _e546_);
                                                            if (_e558_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e561_ = scan_scratch[_e558_];
                                                            let _e562_ = (512u + _e546_);
                                                            if (_e562_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e565_ = scan_scratch[_e562_];
                                                            let _e566_ = (640u + _e546_);
                                                            if (_e566_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e569_ = scan_scratch[_e566_];
                                                            phi_5911_ = type_23_(((_e470_ * _e549_) + (_e473_ * _e557_)), ((_e470_ * _e553_) + (_e473_ * _e561_)), ((_e476_ * _e549_) + (_e479_ * _e557_)), ((_e476_ * _e553_) + (_e479_ * _e561_)), (((_e470_ * _e565_) + (_e473_ * _e569_)) + _e483_), (((_e476_ * _e565_) + (_e479_ * _e569_)) + _e487_));
                                                            phi_5912_ = type_23_(_e549_, _e553_, _e557_, _e561_, _e565_, _e569_);
                                                        } else {
                                                            phi_5911_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            phi_5912_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e593_ = phi_5911_;
                                                        let _e595_ = phi_5912_;
                                                        workgroupBarrier();
                                                        if _e527_ {
                                                            let _e596_ = (_e525_ & 127u);
                                                            if (_e596_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e596_] = _e593_.member;
                                                            let _e601_ = (128u + _e596_);
                                                            if (_e601_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e601_] = _e593_.member_1_;
                                                            let _e605_ = (256u + _e596_);
                                                            if (_e605_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e605_] = _e593_.member_2_;
                                                            let _e609_ = (384u + _e596_);
                                                            if (_e609_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e609_] = _e593_.member_3_;
                                                            let _e613_ = (512u + _e596_);
                                                            if (_e613_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e613_] = _e593_.member_4_;
                                                            let _e617_ = (640u + _e596_);
                                                            if (_e617_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e617_] = _e593_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        let _e620_ = (_e523_ < 128u);
                                                        if _e620_ {
                                                            let _e621_ = (_e523_ & 127u);
                                                            if (_e621_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e624_ = scan_scratch[_e621_];
                                                            let _e625_ = (128u + _e621_);
                                                            if (_e625_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e628_ = scan_scratch[_e625_];
                                                            let _e629_ = (256u + _e621_);
                                                            if (_e629_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e632_ = scan_scratch[_e629_];
                                                            let _e633_ = (384u + _e621_);
                                                            if (_e633_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e636_ = scan_scratch[_e633_];
                                                            let _e637_ = (512u + _e621_);
                                                            if (_e637_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e640_ = scan_scratch[_e637_];
                                                            let _e641_ = (640u + _e621_);
                                                            if (_e641_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e644_ = scan_scratch[_e641_];
                                                            phi_6018_ = type_23_(_e624_, _e628_, _e632_, _e636_, _e640_, _e644_);
                                                        } else {
                                                            phi_6018_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e647_ = phi_6018_;
                                                        phi_6020_ = 1u;
                                                        phi_6023_ = _e647_;
                                                        loop {
                                                            let _e649_ = phi_6020_;
                                                            let _e651_ = phi_6023_;
                                                            let _e652_ = (_e649_ < 128u);
                                                            if _e652_ {
                                                                if _e620_ {
                                                                    let _e653_ = (_e523_ >= _e649_);
                                                                    if _e653_ {
                                                                        let _e655_ = ((_e523_ - _e649_) & 127u);
                                                                        if (_e655_ < 1024u) {
                                                                        } else {
                                                                            phi_14266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e658_ = scan_scratch[_e655_];
                                                                        let _e659_ = (128u + _e655_);
                                                                        if (_e659_ < 1024u) {
                                                                        } else {
                                                                            phi_14266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e662_ = scan_scratch[_e659_];
                                                                        let _e663_ = (256u + _e655_);
                                                                        if (_e663_ < 1024u) {
                                                                        } else {
                                                                            phi_14266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e666_ = scan_scratch[_e663_];
                                                                        let _e667_ = (384u + _e655_);
                                                                        if (_e667_ < 1024u) {
                                                                        } else {
                                                                            phi_14266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e670_ = scan_scratch[_e667_];
                                                                        let _e671_ = (512u + _e655_);
                                                                        if (_e671_ < 1024u) {
                                                                        } else {
                                                                            phi_14266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e674_ = scan_scratch[_e671_];
                                                                        let _e675_ = (640u + _e655_);
                                                                        if (_e675_ < 1024u) {
                                                                        } else {
                                                                            phi_14266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e678_ = scan_scratch[_e675_];
                                                                        phi_6123_ = type_23_(((_e651_.member * _e658_) + (_e651_.member_1_ * _e666_)), ((_e651_.member * _e662_) + (_e651_.member_1_ * _e670_)), ((_e651_.member_2_ * _e658_) + (_e651_.member_3_ * _e666_)), ((_e651_.member_2_ * _e662_) + (_e651_.member_3_ * _e670_)), (((_e651_.member * _e674_) + (_e651_.member_1_ * _e678_)) + _e651_.member_4_), (((_e651_.member_2_ * _e674_) + (_e651_.member_3_ * _e678_)) + _e651_.member_5_));
                                                                    } else {
                                                                        phi_6123_ = type_23_();
                                                                    }
                                                                    let _e707_ = phi_6123_;
                                                                    phi_6125_ = _e707_;
                                                                    phi_6126_ = select(true, false, _e653_);
                                                                } else {
                                                                    phi_6125_ = type_23_();
                                                                    phi_6126_ = true;
                                                                }
                                                                let _e710_ = phi_6125_;
                                                                let _e712_ = phi_6126_;
                                                                if _e712_ {
                                                                    phi_6130_ = _e651_;
                                                                } else {
                                                                    phi_6130_ = _e710_;
                                                                }
                                                                let _e714_ = phi_6130_;
                                                                workgroupBarrier();
                                                                if _e620_ {
                                                                    let _e715_ = (_e523_ & 127u);
                                                                    if (_e715_ < 1024u) {
                                                                    } else {
                                                                        phi_14266_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e715_] = _e714_.member;
                                                                    let _e720_ = (128u + _e715_);
                                                                    if (_e720_ < 1024u) {
                                                                    } else {
                                                                        phi_14266_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e720_] = _e714_.member_1_;
                                                                    let _e724_ = (256u + _e715_);
                                                                    if (_e724_ < 1024u) {
                                                                    } else {
                                                                        phi_14266_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e724_] = _e714_.member_2_;
                                                                    let _e728_ = (384u + _e715_);
                                                                    if (_e728_ < 1024u) {
                                                                    } else {
                                                                        phi_14266_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e728_] = _e714_.member_3_;
                                                                    let _e732_ = (512u + _e715_);
                                                                    if (_e732_ < 1024u) {
                                                                    } else {
                                                                        phi_14266_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e732_] = _e714_.member_4_;
                                                                    let _e736_ = (640u + _e715_);
                                                                    if (_e736_ < 1024u) {
                                                                    } else {
                                                                        phi_14266_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e736_] = _e714_.member_5_;
                                                                    phi_6183_ = _e714_;
                                                                } else {
                                                                    phi_6183_ = _e651_;
                                                                }
                                                                let _e740_ = phi_6183_;
                                                                workgroupBarrier();
                                                                phi_6021_ = (_e649_ << bitcast<u32>(1i));
                                                                phi_6024_ = _e740_;
                                                            } else {
                                                                phi_6021_ = u32();
                                                                phi_6024_ = type_23_();
                                                            }
                                                            let _e744_ = phi_6021_;
                                                            let _e746_ = phi_6024_;
                                                            phi_6020_ = _e744_;
                                                            phi_6023_ = _e746_;
                                                            phi_14266_ = _e399_;
                                                            if !(_e652_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e749_ = phi_14266_;
                                                        phi_14309_ = _e749_;
                                                        if _e749_ {
                                                            break;
                                                        }
                                                        if (_e525_ == 0u) {
                                                            phi_6251_ = _e522_;
                                                        } else {
                                                            let _e752_ = ((_e525_ - 1u) & 127u);
                                                            if (_e752_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e755_ = scan_scratch[_e752_];
                                                            let _e756_ = (128u + _e752_);
                                                            if (_e756_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e759_ = scan_scratch[_e756_];
                                                            let _e760_ = (256u + _e752_);
                                                            if (_e760_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e763_ = scan_scratch[_e760_];
                                                            let _e764_ = (384u + _e752_);
                                                            if (_e764_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e767_ = scan_scratch[_e764_];
                                                            let _e768_ = (512u + _e752_);
                                                            if (_e768_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e771_ = scan_scratch[_e768_];
                                                            let _e772_ = (640u + _e752_);
                                                            if (_e772_ < 1024u) {
                                                            } else {
                                                                phi_14309_ = true;
                                                                break;
                                                            }
                                                            let _e775_ = scan_scratch[_e772_];
                                                            phi_6251_ = array<f32, 2>((((_e755_ * _e522_[0]) + (_e759_ * _e522_[1])) + _e771_), (((_e763_ * _e522_[0]) + (_e767_ * _e522_[1])) + _e775_));
                                                        }
                                                        let _e788_ = phi_6251_;
                                                        if _e527_ {
                                                            phi_6274_ = array<f32, 2>((((_e595_.member * _e788_[0]) + (_e595_.member_1_ * _e788_[1])) + _e595_.member_4_), (((_e595_.member_2_ * _e788_[0]) + (_e595_.member_3_ * _e788_[1])) + _e595_.member_5_));
                                                        } else {
                                                            phi_6274_ = _e788_;
                                                        }
                                                        let _e807_ = phi_6274_;
                                                        workgroupBarrier();
                                                        let _e808_ = (_e296_ == 0u);
                                                        if _e808_ {
                                                            phi_6333_ = 0u;
                                                        } else {
                                                            if (_e296_ <= 256u) {
                                                                phi_6332_ = (_e296_ - 1u);
                                                            } else {
                                                                phi_6332_ = 255u;
                                                            }
                                                            let _e812_ = phi_6332_;
                                                            phi_6333_ = _e812_;
                                                        }
                                                        let _e814_ = phi_6333_;
                                                        if _e808_ {
                                                            if (_e523_ == 0u) {
                                                                scan_scratch[0] = _e522_[0];
                                                                scan_scratch[1] = _e522_[1];
                                                            }
                                                        } else {
                                                            if (_e523_ == _e814_) {
                                                                let _e826_ = bitcast<u32>((((_e470_ * _e807_[0]) + (_e473_ * _e807_[1])) + _e483_));
                                                                let _e827_ = (_e826_ & 2139095040u);
                                                                if (_e827_ == 2139095040u) {
                                                                    phi_6372_ = true;
                                                                } else {
                                                                    phi_6372_ = (_e827_ == 0u);
                                                                }
                                                                let _e831_ = phi_6372_;
                                                                scan_scratch[0] = bitcast<f32>(select(_e826_, 0u, _e831_));
                                                                let _e835_ = bitcast<u32>((((_e476_ * _e807_[0]) + (_e479_ * _e807_[1])) + _e487_));
                                                                let _e836_ = (_e835_ & 2139095040u);
                                                                if (_e836_ == 2139095040u) {
                                                                    phi_6389_ = true;
                                                                } else {
                                                                    phi_6389_ = (_e836_ == 0u);
                                                                }
                                                                let _e840_ = phi_6389_;
                                                                scan_scratch[1] = bitcast<f32>(select(_e835_, 0u, _e840_));
                                                            }
                                                        }
                                                        workgroupBarrier();
                                                        workgroupBarrier();
                                                        phi_6401_ = 0u;
                                                        phi_6404_ = _e807_;
                                                        loop {
                                                            let _e850_ = phi_6401_;
                                                            let _e852_ = phi_6404_;
                                                            let _e853_ = (_e850_ < 4u);
                                                            if _e853_ {
                                                                if _e853_ {
                                                                } else {
                                                                    phi_14282_ = true;
                                                                    break;
                                                                }
                                                                let _e855_ = local_4_[_e850_];
                                                                let _e867_ = (((_e855_.member * _e852_[0]) + (_e855_.member_1_ * _e852_[1])) + _e855_.member_4_);
                                                                let _e871_ = (((_e855_.member_2_ * _e852_[0]) + (_e855_.member_3_ * _e852_[1])) + _e855_.member_5_);
                                                                if _e488_ {
                                                                    if _e853_ {
                                                                    } else {
                                                                        phi_14282_ = true;
                                                                        break;
                                                                    }
                                                                    let _e908_ = bitcast<u32>(_e867_);
                                                                    let _e909_ = (_e908_ & 2139095040u);
                                                                    if (_e909_ == 2139095040u) {
                                                                        phi_6465_ = true;
                                                                    } else {
                                                                        phi_6465_ = (_e909_ == 0u);
                                                                    }
                                                                    let _e913_ = phi_6465_;
                                                                    let _e915_ = bitcast<f32>(select(_e908_, 0u, _e913_));
                                                                    let _e916_ = (_e352_ & 3u);
                                                                    switch bitcast<i32>(_e916_) {
                                                                        case 0: {
                                                                            local[_e850_].x = _e915_;
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            local[_e850_].y = _e915_;
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            local[_e850_].z = _e915_;
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            local[_e850_].w = _e915_;
                                                                            break;
                                                                        }
                                                                    }
                                                                    if _e853_ {
                                                                    } else {
                                                                        phi_14282_ = true;
                                                                        break;
                                                                    }
                                                                    let _e926_ = bitcast<u32>(_e871_);
                                                                    let _e927_ = (_e926_ & 2139095040u);
                                                                    if (_e927_ == 2139095040u) {
                                                                        phi_6497_ = true;
                                                                    } else {
                                                                        phi_6497_ = (_e927_ == 0u);
                                                                    }
                                                                    let _e931_ = phi_6497_;
                                                                    let _e933_ = bitcast<f32>(select(_e926_, 0u, _e931_));
                                                                    switch bitcast<i32>(_e916_) {
                                                                        case 0: {
                                                                            local_1_[_e850_].x = _e933_;
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            local_1_[_e850_].y = _e933_;
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            local_1_[_e850_].z = _e933_;
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            local_1_[_e850_].w = _e933_;
                                                                            break;
                                                                        }
                                                                    }
                                                                } else {
                                                                    if _e853_ {
                                                                    } else {
                                                                        phi_14282_ = true;
                                                                        break;
                                                                    }
                                                                    let _e873_ = bitcast<u32>(_e867_);
                                                                    let _e874_ = (_e873_ & 2139095040u);
                                                                    if (_e874_ == 2139095040u) {
                                                                        phi_6529_ = true;
                                                                    } else {
                                                                        phi_6529_ = (_e874_ == 0u);
                                                                    }
                                                                    let _e878_ = phi_6529_;
                                                                    let _e880_ = bitcast<f32>(select(_e873_, 0u, _e878_));
                                                                    let _e881_ = (_e352_ & 3u);
                                                                    switch bitcast<i32>(_e881_) {
                                                                        case 0: {
                                                                            local_2_[_e850_].x = _e880_;
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            local_2_[_e850_].y = _e880_;
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            local_2_[_e850_].z = _e880_;
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            local_2_[_e850_].w = _e880_;
                                                                            break;
                                                                        }
                                                                    }
                                                                    if _e853_ {
                                                                    } else {
                                                                        phi_14282_ = true;
                                                                        break;
                                                                    }
                                                                    let _e891_ = bitcast<u32>(_e871_);
                                                                    let _e892_ = (_e891_ & 2139095040u);
                                                                    if (_e892_ == 2139095040u) {
                                                                        phi_6561_ = true;
                                                                    } else {
                                                                        phi_6561_ = (_e892_ == 0u);
                                                                    }
                                                                    let _e896_ = phi_6561_;
                                                                    let _e898_ = bitcast<f32>(select(_e891_, 0u, _e896_));
                                                                    switch bitcast<i32>(_e881_) {
                                                                        case 0: {
                                                                            local_3_[_e850_].x = _e898_;
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            local_3_[_e850_].y = _e898_;
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            local_3_[_e850_].z = _e898_;
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            local_3_[_e850_].w = _e898_;
                                                                            break;
                                                                        }
                                                                    }
                                                                }
                                                                phi_6402_ = (_e850_ + 1u);
                                                                phi_6405_ = array<f32, 2>(_e867_, _e871_);
                                                            } else {
                                                                phi_6402_ = u32();
                                                                phi_6405_ = array<f32, 2>();
                                                            }
                                                            let _e945_ = phi_6402_;
                                                            let _e947_ = phi_6405_;
                                                            phi_6401_ = _e945_;
                                                            phi_6404_ = _e947_;
                                                            phi_14282_ = _e749_;
                                                            if !(_e853_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e950_ = phi_14282_;
                                                        phi_14309_ = _e950_;
                                                        if _e950_ {
                                                            break;
                                                        }
                                                        phi_14310_ = _e950_;
                                                        phi_5473_ = (_e352_ + 1u);
                                                    } else {
                                                        phi_14310_ = _e350_;
                                                        phi_5473_ = u32();
                                                    }
                                                    let _e953_ = phi_14310_;
                                                    let _e955_ = phi_5473_;
                                                    phi_14231_ = _e953_;
                                                    phi_5472_ = _e955_;
                                                    phi_14309_ = _e953_;
                                                    if !(_e353_) {
                                                        break;
                                                    }
                                                }
                                                let _e958_ = phi_14309_;
                                                phi_14311_ = _e958_;
                                                if _e958_ {
                                                    break;
                                                }
                                                phi_14312_ = _e958_;
                                                phi_5463_ = (_e347_ + 1u);
                                            } else {
                                                phi_14312_ = _e345_;
                                                phi_5463_ = u32();
                                            }
                                            let _e961_ = phi_14312_;
                                            let _e963_ = phi_5463_;
                                            phi_14232_ = _e961_;
                                            phi_5462_ = _e963_;
                                            phi_14311_ = _e961_;
                                            if !(_e348_) {
                                                break;
                                            }
                                        }
                                        let _e966_ = phi_14311_;
                                        if _e966_ {
                                            break;
                                        }
                                        phi_6581_ = 0u;
                                        loop {
                                            let _e968_ = phi_6581_;
                                            let _e969_ = (_e968_ < 4u);
                                            if _e969_ {
                                                let _e971_ = ((_e111_ * 4u) + _e968_);
                                                if (_e971_ < _e125_) {
                                                    let _e975_ = (_e285_ + ((_e971_ + 1u) * 4u));
                                                    if _e969_ {
                                                    } else {
                                                        phi_14313_ = true;
                                                        break;
                                                    }
                                                    let _e977_ = local[_e968_];
                                                    let _e978_ = (_e975_ < _e105_);
                                                    if _e978_ {
                                                        if _e978_ {
                                                        } else {
                                                            phi_14313_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e975_] = _e977_;
                                                    }
                                                    let _e981_ = (_e975_ + 1u);
                                                    if _e969_ {
                                                    } else {
                                                        phi_14313_ = true;
                                                        break;
                                                    }
                                                    let _e983_ = local_1_[_e968_];
                                                    let _e984_ = (_e981_ < _e105_);
                                                    if _e984_ {
                                                        if _e984_ {
                                                        } else {
                                                            phi_14313_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e981_] = _e983_;
                                                    }
                                                    if _e136_ {
                                                        let _e999_ = (_e975_ + 2u);
                                                        let _e1000_ = (_e999_ < _e105_);
                                                        if _e1000_ {
                                                            if _e1000_ {
                                                            } else {
                                                                phi_14313_ = true;
                                                                break;
                                                            }
                                                            tile_checkpoints.member[_e999_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e1003_ = (_e975_ + 3u);
                                                        let _e1004_ = (_e1003_ < _e105_);
                                                        if _e1004_ {
                                                            if _e1004_ {
                                                            } else {
                                                                phi_14313_ = true;
                                                                break;
                                                            }
                                                            tile_checkpoints.member[_e1003_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                    } else {
                                                        let _e987_ = (_e975_ + 2u);
                                                        if _e969_ {
                                                        } else {
                                                            phi_14313_ = true;
                                                            break;
                                                        }
                                                        let _e989_ = local_2_[_e968_];
                                                        let _e990_ = (_e987_ < _e105_);
                                                        if _e990_ {
                                                            if _e990_ {
                                                            } else {
                                                                phi_14313_ = true;
                                                                break;
                                                            }
                                                            tile_checkpoints.member[_e987_] = _e989_;
                                                        }
                                                        let _e993_ = (_e975_ + 3u);
                                                        if _e969_ {
                                                        } else {
                                                            phi_14313_ = true;
                                                            break;
                                                        }
                                                        let _e995_ = local_3_[_e968_];
                                                        let _e996_ = (_e993_ < _e105_);
                                                        if _e996_ {
                                                            if _e996_ {
                                                            } else {
                                                                phi_14313_ = true;
                                                                break;
                                                            }
                                                            tile_checkpoints.member[_e993_] = _e995_;
                                                        }
                                                    }
                                                }
                                                phi_6582_ = (_e968_ + 1u);
                                            } else {
                                                phi_6582_ = u32();
                                            }
                                            let _e1009_ = phi_6582_;
                                            phi_6581_ = _e1009_;
                                            phi_14313_ = _e966_;
                                            if !(_e969_) {
                                                break;
                                            }
                                        }
                                        let _e1012_ = phi_14313_;
                                        if _e1012_ {
                                            break;
                                        }
                                        phi_14890_ = _e1012_;
                                    } else {
                                        phi_14890_ = false;
                                    }
                                    let _e1014_ = phi_14890_;
                                    phi_14888_ = _e1014_;
                                    phi_6696_ = _e290_;
                                }
                                let _e3291_ = phi_14888_;
                                let _e3293_ = phi_6696_;
                                phi_14886_ = _e3291_;
                                phi_6701_ = select(true, false, _e3293_);
                            } else {
                                phi_14886_ = false;
                                phi_6701_ = true;
                            }
                            let _e3296_ = phi_14886_;
                            let _e3298_ = phi_6701_;
                            if _e3298_ {
                                if _e142_ {
                                    phi_6717_ = 1u;
                                } else {
                                    let _e3301_ = uniforms.member.member_5_;
                                    phi_6717_ = select(_e3301_, _e125_, (_e3301_ == 0u));
                                }
                                let _e3305_ = phi_6717_;
                                let _e3308_ = uniforms.member.member_4_;
                                let _e3311_ = (_e3308_ + (_e96_.x * _e3305_));
                                if (_e3311_ >= _e125_) {
                                } else {
                                    let _e3313_ = (_e3311_ + _e3305_);
                                    let _e3315_ = select(_e125_, _e3313_, (_e3313_ < _e125_));
                                    let _e3317_ = (_e285_ + (_e3311_ * 4u));
                                    let _e3318_ = (_e3317_ < _e105_);
                                    if _e3318_ {
                                        if _e3318_ {
                                        } else {
                                            break;
                                        }
                                        let _e3321_ = tile_checkpoints.member[_e3317_];
                                        phi_6746_ = _e3321_;
                                    } else {
                                        phi_6746_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e3323_ = phi_6746_;
                                    let _e3324_ = (_e3317_ + 1u);
                                    let _e3325_ = (_e3324_ < _e105_);
                                    if _e3325_ {
                                        if _e3325_ {
                                        } else {
                                            break;
                                        }
                                        let _e3328_ = tile_checkpoints.member[_e3324_];
                                        phi_6759_ = _e3328_;
                                    } else {
                                        phi_6759_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e3330_ = phi_6759_;
                                    let _e3331_ = (_e3317_ + 2u);
                                    let _e3332_ = (_e3331_ < _e105_);
                                    if _e3332_ {
                                        if _e3332_ {
                                        } else {
                                            break;
                                        }
                                        let _e3335_ = tile_checkpoints.member[_e3331_];
                                        phi_6772_ = _e3335_;
                                    } else {
                                        phi_6772_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e3337_ = phi_6772_;
                                    let _e3338_ = (_e3317_ + 3u);
                                    let _e3339_ = (_e3338_ < _e105_);
                                    if _e3339_ {
                                        if _e3339_ {
                                        } else {
                                            break;
                                        }
                                        let _e3342_ = tile_checkpoints.member[_e3338_];
                                        phi_6785_ = _e3342_;
                                    } else {
                                        phi_6785_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e3344_ = phi_6785_;
                                    phi_14879_ = _e3296_;
                                    phi_6787_ = _e3344_;
                                    phi_6790_ = _e3337_;
                                    phi_6792_ = _e3330_;
                                    phi_6794_ = _e3323_;
                                    phi_6796_ = _e3311_;
                                    loop {
                                        let _e3346_ = phi_14879_;
                                        let _e3348_ = phi_6787_;
                                        let _e3350_ = phi_6790_;
                                        let _e3352_ = phi_6792_;
                                        let _e3354_ = phi_6794_;
                                        let _e3356_ = phi_6796_;
                                        local_35_ = _e3354_;
                                        local_36_ = _e3354_;
                                        local_37_ = _e3354_;
                                        local_38_ = _e3354_;
                                        local_39_ = _e3352_;
                                        local_40_ = _e3352_;
                                        local_41_ = _e3352_;
                                        local_42_ = _e3352_;
                                        local_43_ = _e3350_;
                                        local_44_ = _e3350_;
                                        local_45_ = _e3350_;
                                        local_46_ = _e3350_;
                                        local_47_ = _e3348_;
                                        local_48_ = _e3348_;
                                        local_49_ = _e3348_;
                                        local_50_ = _e3348_;
                                        let _e3357_ = (_e3356_ < _e3315_);
                                        if _e3357_ {
                                            let _e3358_ = (_e3356_ * 256u);
                                            let _e3359_ = (_e3358_ + _e111_);
                                            let _e3360_ = (_e3359_ < _e122_);
                                            if (_e3358_ >= _e122_) {
                                                phi_6817_ = 0u;
                                            } else {
                                                let _e3362_ = (_e122_ - _e3358_);
                                                phi_6817_ = select(_e3362_, 256u, (_e3362_ > 256u));
                                            }
                                            let _e3366_ = phi_6817_;
                                            if (_e3356_ > _e3311_) {
                                                if (_e111_ == 0u) {
                                                    let _e3370_ = (_e285_ + (_e3356_ * 4u));
                                                    let _e3372_ = bitcast<u32>(_e3354_.x);
                                                    let _e3373_ = (_e3372_ & 2139095040u);
                                                    if (_e3373_ == 2139095040u) {
                                                        phi_6839_ = true;
                                                    } else {
                                                        phi_6839_ = (_e3373_ == 0u);
                                                    }
                                                    let _e3377_ = phi_6839_;
                                                    let _e3381_ = bitcast<u32>(_e3354_.y);
                                                    let _e3382_ = (_e3381_ & 2139095040u);
                                                    if (_e3382_ == 2139095040u) {
                                                        phi_6856_ = true;
                                                    } else {
                                                        phi_6856_ = (_e3382_ == 0u);
                                                    }
                                                    let _e3386_ = phi_6856_;
                                                    let _e3390_ = bitcast<u32>(_e3354_.z);
                                                    let _e3391_ = (_e3390_ & 2139095040u);
                                                    if (_e3391_ == 2139095040u) {
                                                        phi_6873_ = true;
                                                    } else {
                                                        phi_6873_ = (_e3391_ == 0u);
                                                    }
                                                    let _e3395_ = phi_6873_;
                                                    let _e3399_ = bitcast<u32>(_e3354_.w);
                                                    let _e3400_ = (_e3399_ & 2139095040u);
                                                    if (_e3400_ == 2139095040u) {
                                                        phi_6890_ = true;
                                                    } else {
                                                        phi_6890_ = (_e3400_ == 0u);
                                                    }
                                                    let _e3404_ = phi_6890_;
                                                    let _e3408_ = (_e3370_ < _e105_);
                                                    if _e3408_ {
                                                        if _e3408_ {
                                                        } else {
                                                            phi_15300_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e3370_] = vec4<f32>(bitcast<f32>(select(_e3372_, 0u, _e3377_)), bitcast<f32>(select(_e3381_, 0u, _e3386_)), bitcast<f32>(select(_e3390_, 0u, _e3395_)), bitcast<f32>(select(_e3399_, 0u, _e3404_)));
                                                    }
                                                    let _e3411_ = (_e3370_ + 1u);
                                                    let _e3413_ = bitcast<u32>(_e3352_.x);
                                                    let _e3414_ = (_e3413_ & 2139095040u);
                                                    if (_e3414_ == 2139095040u) {
                                                        phi_6919_ = true;
                                                    } else {
                                                        phi_6919_ = (_e3414_ == 0u);
                                                    }
                                                    let _e3418_ = phi_6919_;
                                                    let _e3422_ = bitcast<u32>(_e3352_.y);
                                                    let _e3423_ = (_e3422_ & 2139095040u);
                                                    if (_e3423_ == 2139095040u) {
                                                        phi_6936_ = true;
                                                    } else {
                                                        phi_6936_ = (_e3423_ == 0u);
                                                    }
                                                    let _e3427_ = phi_6936_;
                                                    let _e3431_ = bitcast<u32>(_e3352_.z);
                                                    let _e3432_ = (_e3431_ & 2139095040u);
                                                    if (_e3432_ == 2139095040u) {
                                                        phi_6953_ = true;
                                                    } else {
                                                        phi_6953_ = (_e3432_ == 0u);
                                                    }
                                                    let _e3436_ = phi_6953_;
                                                    let _e3440_ = bitcast<u32>(_e3352_.w);
                                                    let _e3441_ = (_e3440_ & 2139095040u);
                                                    if (_e3441_ == 2139095040u) {
                                                        phi_6970_ = true;
                                                    } else {
                                                        phi_6970_ = (_e3441_ == 0u);
                                                    }
                                                    let _e3445_ = phi_6970_;
                                                    let _e3449_ = (_e3411_ < _e105_);
                                                    if _e3449_ {
                                                        if _e3449_ {
                                                        } else {
                                                            phi_15300_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e3411_] = vec4<f32>(bitcast<f32>(select(_e3413_, 0u, _e3418_)), bitcast<f32>(select(_e3422_, 0u, _e3427_)), bitcast<f32>(select(_e3431_, 0u, _e3436_)), bitcast<f32>(select(_e3440_, 0u, _e3445_)));
                                                    }
                                                    if _e136_ {
                                                        let _e3534_ = (_e3370_ + 2u);
                                                        let _e3535_ = (_e3534_ < _e105_);
                                                        if _e3535_ {
                                                            if _e3535_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            tile_checkpoints.member[_e3534_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e3538_ = (_e3370_ + 3u);
                                                        let _e3539_ = (_e3538_ < _e105_);
                                                        if _e3539_ {
                                                            if _e3539_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            tile_checkpoints.member[_e3538_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                    } else {
                                                        let _e3452_ = (_e3370_ + 2u);
                                                        let _e3454_ = bitcast<u32>(_e3350_.x);
                                                        let _e3455_ = (_e3454_ & 2139095040u);
                                                        if (_e3455_ == 2139095040u) {
                                                            phi_7024_ = true;
                                                        } else {
                                                            phi_7024_ = (_e3455_ == 0u);
                                                        }
                                                        let _e3459_ = phi_7024_;
                                                        let _e3463_ = bitcast<u32>(_e3350_.y);
                                                        let _e3464_ = (_e3463_ & 2139095040u);
                                                        if (_e3464_ == 2139095040u) {
                                                            phi_7041_ = true;
                                                        } else {
                                                            phi_7041_ = (_e3464_ == 0u);
                                                        }
                                                        let _e3468_ = phi_7041_;
                                                        let _e3472_ = bitcast<u32>(_e3350_.z);
                                                        let _e3473_ = (_e3472_ & 2139095040u);
                                                        if (_e3473_ == 2139095040u) {
                                                            phi_7058_ = true;
                                                        } else {
                                                            phi_7058_ = (_e3473_ == 0u);
                                                        }
                                                        let _e3477_ = phi_7058_;
                                                        let _e3481_ = bitcast<u32>(_e3350_.w);
                                                        let _e3482_ = (_e3481_ & 2139095040u);
                                                        if (_e3482_ == 2139095040u) {
                                                            phi_7075_ = true;
                                                        } else {
                                                            phi_7075_ = (_e3482_ == 0u);
                                                        }
                                                        let _e3486_ = phi_7075_;
                                                        let _e3490_ = (_e3452_ < _e105_);
                                                        if _e3490_ {
                                                            if _e3490_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            tile_checkpoints.member[_e3452_] = vec4<f32>(bitcast<f32>(select(_e3454_, 0u, _e3459_)), bitcast<f32>(select(_e3463_, 0u, _e3468_)), bitcast<f32>(select(_e3472_, 0u, _e3477_)), bitcast<f32>(select(_e3481_, 0u, _e3486_)));
                                                        }
                                                        let _e3493_ = (_e3370_ + 3u);
                                                        let _e3495_ = bitcast<u32>(_e3348_.x);
                                                        let _e3496_ = (_e3495_ & 2139095040u);
                                                        if (_e3496_ == 2139095040u) {
                                                            phi_7104_ = true;
                                                        } else {
                                                            phi_7104_ = (_e3496_ == 0u);
                                                        }
                                                        let _e3500_ = phi_7104_;
                                                        let _e3504_ = bitcast<u32>(_e3348_.y);
                                                        let _e3505_ = (_e3504_ & 2139095040u);
                                                        if (_e3505_ == 2139095040u) {
                                                            phi_7121_ = true;
                                                        } else {
                                                            phi_7121_ = (_e3505_ == 0u);
                                                        }
                                                        let _e3509_ = phi_7121_;
                                                        let _e3513_ = bitcast<u32>(_e3348_.z);
                                                        let _e3514_ = (_e3513_ & 2139095040u);
                                                        if (_e3514_ == 2139095040u) {
                                                            phi_7138_ = true;
                                                        } else {
                                                            phi_7138_ = (_e3514_ == 0u);
                                                        }
                                                        let _e3518_ = phi_7138_;
                                                        let _e3522_ = bitcast<u32>(_e3348_.w);
                                                        let _e3523_ = (_e3522_ & 2139095040u);
                                                        if (_e3523_ == 2139095040u) {
                                                            phi_7155_ = true;
                                                        } else {
                                                            phi_7155_ = (_e3523_ == 0u);
                                                        }
                                                        let _e3527_ = phi_7155_;
                                                        let _e3531_ = (_e3493_ < _e105_);
                                                        if _e3531_ {
                                                            if _e3531_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            tile_checkpoints.member[_e3493_] = vec4<f32>(bitcast<f32>(select(_e3495_, 0u, _e3500_)), bitcast<f32>(select(_e3504_, 0u, _e3509_)), bitcast<f32>(select(_e3513_, 0u, _e3518_)), bitcast<f32>(select(_e3522_, 0u, _e3527_)));
                                                        }
                                                    }
                                                }
                                            }
                                            workgroupBarrier();
                                            let _e3543_ = ((_e131_ * _e122_) + _e3359_);
                                            if _e3360_ {
                                                if (_e145_ == 0u) {
                                                    let _e3638_ = (((_e96_.z * _e122_) + _e3359_) * _e146_);
                                                    let _e3639_ = (_e3638_ < _e99_);
                                                    if _e3639_ {
                                                        if _e3639_ {
                                                        } else {
                                                            phi_15300_ = true;
                                                            break;
                                                        }
                                                        let _e3642_ = inputs.member[_e3638_];
                                                        phi_7195_ = _e3642_;
                                                    } else {
                                                        phi_7195_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e3644_ = phi_7195_;
                                                    if _e136_ {
                                                        phi_7212_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    } else {
                                                        let _e3645_ = (_e3638_ + 1u);
                                                        let _e3646_ = (_e3645_ < _e99_);
                                                        if _e3646_ {
                                                            if _e3646_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e3649_ = inputs.member[_e3645_];
                                                            phi_7211_ = _e3649_;
                                                        } else {
                                                            phi_7211_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e3651_ = phi_7211_;
                                                        phi_7212_ = _e3651_;
                                                    }
                                                    let _e3653_ = phi_7212_;
                                                    if _e136_ {
                                                        let _e3860_ = bitcast<u32>(_e3644_.x);
                                                        let _e3861_ = (_e3860_ & 2139095040u);
                                                        if (_e3861_ == 2139095040u) {
                                                            phi_7227_ = true;
                                                        } else {
                                                            phi_7227_ = (_e3861_ == 0u);
                                                        }
                                                        let _e3865_ = phi_7227_;
                                                        let _e3867_ = bitcast<f32>(select(_e3860_, 0u, _e3865_));
                                                        let _e3869_ = bitcast<u32>(_e3644_.y);
                                                        let _e3870_ = (_e3869_ & 2139095040u);
                                                        if (_e3870_ == 2139095040u) {
                                                            phi_7244_ = true;
                                                        } else {
                                                            phi_7244_ = (_e3870_ == 0u);
                                                        }
                                                        let _e3874_ = phi_7244_;
                                                        let _e3876_ = bitcast<f32>(select(_e3869_, 0u, _e3874_));
                                                        let _e3878_ = bitcast<u32>(_e3644_.z);
                                                        let _e3879_ = (_e3878_ & 2139095040u);
                                                        if (_e3879_ == 2139095040u) {
                                                            phi_7261_ = true;
                                                        } else {
                                                            phi_7261_ = (_e3879_ == 0u);
                                                        }
                                                        let _e3883_ = phi_7261_;
                                                        let _e3885_ = bitcast<f32>(select(_e3878_, 0u, _e3883_));
                                                        let _e3918_ = bitcast<u32>((((_e247_.x * _e3867_) + (_e261_.x * _e3876_)) + (_e275_.x * _e3885_)));
                                                        let _e3919_ = (_e3918_ & 2139095040u);
                                                        if (_e3919_ == 2139095040u) {
                                                            phi_7309_ = true;
                                                        } else {
                                                            phi_7309_ = (_e3919_ == 0u);
                                                        }
                                                        let _e3923_ = phi_7309_;
                                                        let _e3926_ = bitcast<u32>((((_e247_.y * _e3867_) + (_e261_.y * _e3876_)) + (_e275_.y * _e3885_)));
                                                        let _e3927_ = (_e3926_ & 2139095040u);
                                                        if (_e3927_ == 2139095040u) {
                                                            phi_7325_ = true;
                                                        } else {
                                                            phi_7325_ = (_e3927_ == 0u);
                                                        }
                                                        let _e3931_ = phi_7325_;
                                                        let _e3934_ = bitcast<u32>((((_e247_.z * _e3867_) + (_e261_.z * _e3876_)) + (_e275_.z * _e3885_)));
                                                        let _e3935_ = (_e3934_ & 2139095040u);
                                                        if (_e3935_ == 2139095040u) {
                                                            phi_7341_ = true;
                                                        } else {
                                                            phi_7341_ = (_e3935_ == 0u);
                                                        }
                                                        let _e3939_ = phi_7341_;
                                                        let _e3942_ = bitcast<u32>((((_e247_.w * _e3867_) + (_e261_.w * _e3876_)) + (_e275_.w * _e3885_)));
                                                        let _e3943_ = (_e3942_ & 2139095040u);
                                                        if (_e3943_ == 2139095040u) {
                                                            phi_7357_ = true;
                                                        } else {
                                                            phi_7357_ = (_e3943_ == 0u);
                                                        }
                                                        let _e3947_ = phi_7357_;
                                                        let _e3950_ = vec4<f32>(bitcast<f32>(select(_e3918_, 0u, _e3923_)), bitcast<f32>(select(_e3926_, 0u, _e3931_)), bitcast<f32>(select(_e3934_, 0u, _e3939_)), bitcast<f32>(select(_e3942_, 0u, _e3947_)));
                                                        phi_7682_ = type_27_(_e3950_, _e3950_);
                                                    } else {
                                                        let _e3655_ = bitcast<u32>(_e3644_.x);
                                                        let _e3656_ = (_e3655_ & 2139095040u);
                                                        if (_e3656_ == 2139095040u) {
                                                            phi_7376_ = true;
                                                        } else {
                                                            phi_7376_ = (_e3656_ == 0u);
                                                        }
                                                        let _e3660_ = phi_7376_;
                                                        let _e3662_ = bitcast<f32>(select(_e3655_, 0u, _e3660_));
                                                        let _e3664_ = bitcast<u32>(_e3644_.y);
                                                        let _e3665_ = (_e3664_ & 2139095040u);
                                                        if (_e3665_ == 2139095040u) {
                                                            phi_7393_ = true;
                                                        } else {
                                                            phi_7393_ = (_e3665_ == 0u);
                                                        }
                                                        let _e3669_ = phi_7393_;
                                                        let _e3671_ = bitcast<f32>(select(_e3664_, 0u, _e3669_));
                                                        let _e3673_ = bitcast<u32>(_e3644_.z);
                                                        let _e3674_ = (_e3673_ & 2139095040u);
                                                        if (_e3674_ == 2139095040u) {
                                                            phi_7410_ = true;
                                                        } else {
                                                            phi_7410_ = (_e3674_ == 0u);
                                                        }
                                                        let _e3678_ = phi_7410_;
                                                        let _e3680_ = bitcast<f32>(select(_e3673_, 0u, _e3678_));
                                                        let _e3682_ = bitcast<u32>(_e3644_.w);
                                                        let _e3683_ = (_e3682_ & 2139095040u);
                                                        if (_e3683_ == 2139095040u) {
                                                            phi_7427_ = true;
                                                        } else {
                                                            phi_7427_ = (_e3683_ == 0u);
                                                        }
                                                        let _e3687_ = phi_7427_;
                                                        let _e3689_ = bitcast<f32>(select(_e3682_, 0u, _e3687_));
                                                        let _e3691_ = bitcast<u32>(_e3653_.x);
                                                        let _e3692_ = (_e3691_ & 2139095040u);
                                                        if (_e3692_ == 2139095040u) {
                                                            phi_7444_ = true;
                                                        } else {
                                                            phi_7444_ = (_e3692_ == 0u);
                                                        }
                                                        let _e3696_ = phi_7444_;
                                                        let _e3698_ = bitcast<f32>(select(_e3691_, 0u, _e3696_));
                                                        let _e3700_ = bitcast<u32>(_e3653_.y);
                                                        let _e3701_ = (_e3700_ & 2139095040u);
                                                        if (_e3701_ == 2139095040u) {
                                                            phi_7461_ = true;
                                                        } else {
                                                            phi_7461_ = (_e3701_ == 0u);
                                                        }
                                                        let _e3705_ = phi_7461_;
                                                        let _e3707_ = bitcast<f32>(select(_e3700_, 0u, _e3705_));
                                                        let _e3709_ = (0.5f * (_e3662_ + _e3671_));
                                                        let _e3711_ = (0.5f * (_e3662_ - _e3671_));
                                                        let _e3713_ = (0.5f * (_e3680_ + _e3689_));
                                                        let _e3715_ = (0.5f * (_e3680_ - _e3689_));
                                                        let _e3717_ = (0.5f * (_e3698_ + _e3707_));
                                                        let _e3719_ = (0.5f * (_e3698_ - _e3707_));
                                                        let _e3748_ = (((_e247_.x * _e3709_) + (_e261_.x * _e3713_)) + (_e275_.x * _e3717_));
                                                        let _e3749_ = (((_e247_.y * _e3709_) + (_e261_.y * _e3713_)) + (_e275_.y * _e3717_));
                                                        let _e3750_ = (((_e247_.z * _e3709_) + (_e261_.z * _e3713_)) + (_e275_.z * _e3717_));
                                                        let _e3751_ = (((_e247_.w * _e3709_) + (_e261_.w * _e3713_)) + (_e275_.w * _e3717_));
                                                        let _e3780_ = (((_e254_.x * _e3711_) + (_e268_.x * _e3715_)) + (_e282_.x * _e3719_));
                                                        let _e3781_ = (((_e254_.y * _e3711_) + (_e268_.y * _e3715_)) + (_e282_.y * _e3719_));
                                                        let _e3782_ = (((_e254_.z * _e3711_) + (_e268_.z * _e3715_)) + (_e282_.z * _e3719_));
                                                        let _e3783_ = (((_e254_.w * _e3711_) + (_e268_.w * _e3715_)) + (_e282_.w * _e3719_));
                                                        let _e3788_ = bitcast<u32>((_e3748_ + _e3780_));
                                                        let _e3789_ = (_e3788_ & 2139095040u);
                                                        if (_e3789_ == 2139095040u) {
                                                            phi_7557_ = true;
                                                        } else {
                                                            phi_7557_ = (_e3789_ == 0u);
                                                        }
                                                        let _e3793_ = phi_7557_;
                                                        let _e3796_ = bitcast<u32>((_e3749_ + _e3781_));
                                                        let _e3797_ = (_e3796_ & 2139095040u);
                                                        if (_e3797_ == 2139095040u) {
                                                            phi_7573_ = true;
                                                        } else {
                                                            phi_7573_ = (_e3797_ == 0u);
                                                        }
                                                        let _e3801_ = phi_7573_;
                                                        let _e3804_ = bitcast<u32>((_e3750_ + _e3782_));
                                                        let _e3805_ = (_e3804_ & 2139095040u);
                                                        if (_e3805_ == 2139095040u) {
                                                            phi_7589_ = true;
                                                        } else {
                                                            phi_7589_ = (_e3805_ == 0u);
                                                        }
                                                        let _e3809_ = phi_7589_;
                                                        let _e3812_ = bitcast<u32>((_e3751_ + _e3783_));
                                                        let _e3813_ = (_e3812_ & 2139095040u);
                                                        if (_e3813_ == 2139095040u) {
                                                            phi_7605_ = true;
                                                        } else {
                                                            phi_7605_ = (_e3813_ == 0u);
                                                        }
                                                        let _e3817_ = phi_7605_;
                                                        let _e3825_ = bitcast<u32>((_e3748_ - _e3780_));
                                                        let _e3826_ = (_e3825_ & 2139095040u);
                                                        if (_e3826_ == 2139095040u) {
                                                            phi_7626_ = true;
                                                        } else {
                                                            phi_7626_ = (_e3826_ == 0u);
                                                        }
                                                        let _e3830_ = phi_7626_;
                                                        let _e3833_ = bitcast<u32>((_e3749_ - _e3781_));
                                                        let _e3834_ = (_e3833_ & 2139095040u);
                                                        if (_e3834_ == 2139095040u) {
                                                            phi_7642_ = true;
                                                        } else {
                                                            phi_7642_ = (_e3834_ == 0u);
                                                        }
                                                        let _e3838_ = phi_7642_;
                                                        let _e3841_ = bitcast<u32>((_e3750_ - _e3782_));
                                                        let _e3842_ = (_e3841_ & 2139095040u);
                                                        if (_e3842_ == 2139095040u) {
                                                            phi_7658_ = true;
                                                        } else {
                                                            phi_7658_ = (_e3842_ == 0u);
                                                        }
                                                        let _e3846_ = phi_7658_;
                                                        let _e3849_ = bitcast<u32>((_e3751_ - _e3783_));
                                                        let _e3850_ = (_e3849_ & 2139095040u);
                                                        if (_e3850_ == 2139095040u) {
                                                            phi_7674_ = true;
                                                        } else {
                                                            phi_7674_ = (_e3850_ == 0u);
                                                        }
                                                        let _e3854_ = phi_7674_;
                                                        phi_7682_ = type_27_(vec4<f32>(bitcast<f32>(select(_e3788_, 0u, _e3793_)), bitcast<f32>(select(_e3796_, 0u, _e3801_)), bitcast<f32>(select(_e3804_, 0u, _e3809_)), bitcast<f32>(select(_e3812_, 0u, _e3817_))), vec4<f32>(bitcast<f32>(select(_e3825_, 0u, _e3830_)), bitcast<f32>(select(_e3833_, 0u, _e3838_)), bitcast<f32>(select(_e3841_, 0u, _e3846_)), bitcast<f32>(select(_e3849_, 0u, _e3854_))));
                                                    }
                                                    let _e3953_ = phi_7682_;
                                                    phi_7852_ = _e3953_;
                                                } else {
                                                    let _e3545_ = (_e3543_ * _e146_);
                                                    let _e3546_ = (_e3545_ < _e99_);
                                                    if _e3546_ {
                                                        if _e3546_ {
                                                        } else {
                                                            phi_15300_ = true;
                                                            break;
                                                        }
                                                        let _e3549_ = inputs.member[_e3545_];
                                                        phi_7695_ = _e3549_;
                                                    } else {
                                                        phi_7695_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e3551_ = phi_7695_;
                                                    let _e3553_ = bitcast<u32>(_e3551_.x);
                                                    let _e3554_ = (_e3553_ & 2139095040u);
                                                    if (_e3554_ == 2139095040u) {
                                                        phi_7707_ = true;
                                                    } else {
                                                        phi_7707_ = (_e3554_ == 0u);
                                                    }
                                                    let _e3558_ = phi_7707_;
                                                    let _e3562_ = bitcast<u32>(_e3551_.y);
                                                    let _e3563_ = (_e3562_ & 2139095040u);
                                                    if (_e3563_ == 2139095040u) {
                                                        phi_7724_ = true;
                                                    } else {
                                                        phi_7724_ = (_e3563_ == 0u);
                                                    }
                                                    let _e3567_ = phi_7724_;
                                                    let _e3571_ = bitcast<u32>(_e3551_.z);
                                                    let _e3572_ = (_e3571_ & 2139095040u);
                                                    if (_e3572_ == 2139095040u) {
                                                        phi_7741_ = true;
                                                    } else {
                                                        phi_7741_ = (_e3572_ == 0u);
                                                    }
                                                    let _e3576_ = phi_7741_;
                                                    let _e3580_ = bitcast<u32>(_e3551_.w);
                                                    let _e3581_ = (_e3580_ & 2139095040u);
                                                    if (_e3581_ == 2139095040u) {
                                                        phi_7758_ = true;
                                                    } else {
                                                        phi_7758_ = (_e3581_ == 0u);
                                                    }
                                                    let _e3585_ = phi_7758_;
                                                    if _e136_ {
                                                        phi_7850_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    } else {
                                                        let _e3589_ = (_e3545_ + 1u);
                                                        let _e3590_ = (_e3589_ < _e99_);
                                                        if _e3590_ {
                                                            if _e3590_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e3593_ = inputs.member[_e3589_];
                                                            phi_7780_ = _e3593_;
                                                        } else {
                                                            phi_7780_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e3595_ = phi_7780_;
                                                        let _e3597_ = bitcast<u32>(_e3595_.x);
                                                        let _e3598_ = (_e3597_ & 2139095040u);
                                                        if (_e3598_ == 2139095040u) {
                                                            phi_7792_ = true;
                                                        } else {
                                                            phi_7792_ = (_e3598_ == 0u);
                                                        }
                                                        let _e3602_ = phi_7792_;
                                                        let _e3606_ = bitcast<u32>(_e3595_.y);
                                                        let _e3607_ = (_e3606_ & 2139095040u);
                                                        if (_e3607_ == 2139095040u) {
                                                            phi_7809_ = true;
                                                        } else {
                                                            phi_7809_ = (_e3607_ == 0u);
                                                        }
                                                        let _e3611_ = phi_7809_;
                                                        let _e3615_ = bitcast<u32>(_e3595_.z);
                                                        let _e3616_ = (_e3615_ & 2139095040u);
                                                        if (_e3616_ == 2139095040u) {
                                                            phi_7826_ = true;
                                                        } else {
                                                            phi_7826_ = (_e3616_ == 0u);
                                                        }
                                                        let _e3620_ = phi_7826_;
                                                        let _e3624_ = bitcast<u32>(_e3595_.w);
                                                        let _e3625_ = (_e3624_ & 2139095040u);
                                                        if (_e3625_ == 2139095040u) {
                                                            phi_7843_ = true;
                                                        } else {
                                                            phi_7843_ = (_e3625_ == 0u);
                                                        }
                                                        let _e3629_ = phi_7843_;
                                                        phi_7850_ = vec4<f32>(bitcast<f32>(select(_e3597_, 0u, _e3602_)), bitcast<f32>(select(_e3606_, 0u, _e3611_)), bitcast<f32>(select(_e3615_, 0u, _e3620_)), bitcast<f32>(select(_e3624_, 0u, _e3629_)));
                                                    }
                                                    let _e3634_ = phi_7850_;
                                                    phi_7852_ = type_27_(vec4<f32>(bitcast<f32>(select(_e3553_, 0u, _e3558_)), bitcast<f32>(select(_e3562_, 0u, _e3567_)), bitcast<f32>(select(_e3571_, 0u, _e3576_)), bitcast<f32>(select(_e3580_, 0u, _e3585_))), _e3634_);
                                                }
                                                let _e3955_ = phi_7852_;
                                                phi_7854_ = _e3955_;
                                            } else {
                                                phi_7854_ = type_27_(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                            }
                                            let _e3957_ = phi_7854_;
                                            if _e3360_ {
                                                if _e140_ {
                                                    let _e3960_ = (_e3543_ * _e147_);
                                                    if _e136_ {
                                                        let _e3988_ = (_e3960_ < _e101_);
                                                        if _e3988_ {
                                                            if _e3988_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e3991_ = mod_inputs.member[_e3960_];
                                                            phi_7878_ = _e3991_;
                                                        } else {
                                                            phi_7878_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e3993_ = phi_7878_;
                                                        let _e3994_ = (_e3960_ + 1u);
                                                        let _e3995_ = (_e3994_ < _e101_);
                                                        if _e3995_ {
                                                            if _e3995_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e3998_ = mod_inputs.member[_e3994_];
                                                            phi_7891_ = _e3998_;
                                                        } else {
                                                            phi_7891_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e4000_ = phi_7891_;
                                                        phi_7943_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        phi_7944_ = _e4000_;
                                                        phi_7945_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        phi_7946_ = _e3993_;
                                                    } else {
                                                        let _e3961_ = (_e3960_ < _e101_);
                                                        if _e3961_ {
                                                            if _e3961_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e3964_ = mod_inputs.member[_e3960_];
                                                            phi_7903_ = _e3964_;
                                                        } else {
                                                            phi_7903_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e3966_ = phi_7903_;
                                                        let _e3967_ = (_e3960_ + 1u);
                                                        let _e3968_ = (_e3967_ < _e101_);
                                                        if _e3968_ {
                                                            if _e3968_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e3971_ = mod_inputs.member[_e3967_];
                                                            phi_7916_ = _e3971_;
                                                        } else {
                                                            phi_7916_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e3973_ = phi_7916_;
                                                        let _e3974_ = (_e3960_ + 2u);
                                                        let _e3975_ = (_e3974_ < _e101_);
                                                        if _e3975_ {
                                                            if _e3975_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e3978_ = mod_inputs.member[_e3974_];
                                                            phi_7929_ = _e3978_;
                                                        } else {
                                                            phi_7929_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e3980_ = phi_7929_;
                                                        let _e3981_ = (_e3960_ + 3u);
                                                        let _e3982_ = (_e3981_ < _e101_);
                                                        if _e3982_ {
                                                            if _e3982_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e3985_ = mod_inputs.member[_e3981_];
                                                            phi_7942_ = _e3985_;
                                                        } else {
                                                            phi_7942_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e3987_ = phi_7942_;
                                                        phi_7943_ = _e3987_;
                                                        phi_7944_ = _e3980_;
                                                        phi_7945_ = _e3973_;
                                                        phi_7946_ = _e3966_;
                                                    }
                                                    let _e4002_ = phi_7943_;
                                                    let _e4004_ = phi_7944_;
                                                    let _e4006_ = phi_7945_;
                                                    let _e4008_ = phi_7946_;
                                                    phi_7947_ = _e4002_;
                                                    phi_7948_ = _e4004_;
                                                    phi_7949_ = _e4006_;
                                                    phi_7950_ = _e4008_;
                                                } else {
                                                    phi_7947_ = vec4<f32>();
                                                    phi_7948_ = vec4<f32>();
                                                    phi_7949_ = vec4<f32>();
                                                    phi_7950_ = vec4<f32>();
                                                }
                                                let _e4010_ = phi_7947_;
                                                let _e4012_ = phi_7948_;
                                                let _e4014_ = phi_7949_;
                                                let _e4016_ = phi_7950_;
                                                phi_7952_ = _e4010_;
                                                phi_7953_ = _e4012_;
                                                phi_7954_ = _e4014_;
                                                phi_7955_ = _e4016_;
                                                phi_7956_ = select(true, false, _e140_);
                                            } else {
                                                phi_7952_ = vec4<f32>();
                                                phi_7953_ = vec4<f32>();
                                                phi_7954_ = vec4<f32>();
                                                phi_7955_ = vec4<f32>();
                                                phi_7956_ = true;
                                            }
                                            let _e4019_ = phi_7952_;
                                            let _e4021_ = phi_7953_;
                                            let _e4023_ = phi_7954_;
                                            let _e4025_ = phi_7955_;
                                            let _e4027_ = phi_7956_;
                                            let _e4028_ = vec4(_e4027_);
                                            let _e4029_ = select(_e4019_, vec4<f32>(0f, 0f, 0f, 0f), _e4028_);
                                            let _e4030_ = select(_e4021_, vec4<f32>(0f, 0f, 0f, 0f), _e4028_);
                                            let _e4031_ = select(_e4023_, vec4<f32>(0f, 0f, 0f, 0f), _e4028_);
                                            let _e4032_ = select(_e4025_, vec4<f32>(0f, 0f, 0f, 0f), _e4028_);
                                            phi_14829_ = _e3346_;
                                            phi_7965_ = _e3348_;
                                            phi_7968_ = _e3350_;
                                            phi_7970_ = _e3352_;
                                            phi_7972_ = _e3354_;
                                            phi_7974_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_7976_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_7978_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_7980_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_7982_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_7984_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_7986_ = 0u;
                                            loop {
                                                let _e4034_ = phi_14829_;
                                                let _e4036_ = phi_7965_;
                                                let _e4038_ = phi_7968_;
                                                let _e4040_ = phi_7970_;
                                                let _e4042_ = phi_7972_;
                                                let _e4044_ = phi_7974_;
                                                let _e4046_ = phi_7976_;
                                                let _e4048_ = phi_7978_;
                                                let _e4050_ = phi_7980_;
                                                let _e4052_ = phi_7982_;
                                                let _e4054_ = phi_7984_;
                                                let _e4056_ = phi_7986_;
                                                local_9_ = _e4054_;
                                                local_10_ = _e4054_;
                                                local_11_ = _e4054_;
                                                local_12_ = _e4054_;
                                                local_13_ = _e4052_;
                                                local_14_ = _e4052_;
                                                local_15_ = _e4052_;
                                                local_16_ = _e4052_;
                                                local_17_ = _e4048_;
                                                local_18_ = _e4048_;
                                                local_19_ = _e4048_;
                                                local_20_ = _e4048_;
                                                local_21_ = _e4046_;
                                                local_22_ = _e4046_;
                                                local_23_ = _e4046_;
                                                local_24_ = _e4046_;
                                                local_25_ = _e4054_;
                                                local_26_ = _e4052_;
                                                local_27_ = _e4048_;
                                                local_28_ = _e4046_;
                                                local_29_ = _e4054_;
                                                local_30_ = _e4052_;
                                                local_31_ = _e4050_;
                                                local_32_ = _e4048_;
                                                local_33_ = _e4046_;
                                                local_34_ = _e4044_;
                                                local_55_ = _e4036_;
                                                local_56_ = _e4038_;
                                                local_57_ = _e4040_;
                                                local_58_ = _e4042_;
                                                let _e4057_ = (_e4056_ < 4u);
                                                if _e4057_ {
                                                    let _e4058_ = (_e4056_ & 3u);
                                                    switch bitcast<i32>(_e4058_) {
                                                        case 0: {
                                                            phi_8004_ = _e155_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8004_ = _e155_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8004_ = _e155_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8004_ = _e155_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4065_ = phi_8004_;
                                                    let _e4066_ = bitcast<u32>(_e4065_);
                                                    let _e4067_ = (_e4066_ & 2139095040u);
                                                    let _e4068_ = (_e4067_ == 2139095040u);
                                                    if _e4068_ {
                                                        if ((_e4066_ & 2147483647u) > 2139095040u) {
                                                            phi_8070_ = 0.00001f;
                                                        } else {
                                                            if ((_e4066_ & 2147483648u) == 0u) {
                                                                phi_8069_ = 64f;
                                                            } else {
                                                                phi_8069_ = 0.00001f;
                                                            }
                                                            let _e4085_ = phi_8069_;
                                                            phi_8070_ = _e4085_;
                                                        }
                                                        let _e4087_ = phi_8070_;
                                                        phi_8129_ = _e4087_;
                                                    } else {
                                                        if (_e4065_ < 0.00001f) {
                                                            phi_8128_ = 0.00001f;
                                                        } else {
                                                            if (_e4065_ > 64f) {
                                                                phi_8127_ = 64f;
                                                            } else {
                                                                if _e4068_ {
                                                                    phi_8121_ = true;
                                                                } else {
                                                                    phi_8121_ = (_e4067_ == 0u);
                                                                }
                                                                let _e4073_ = phi_8121_;
                                                                phi_8127_ = bitcast<f32>(select(_e4066_, 0u, _e4073_));
                                                            }
                                                            let _e4077_ = phi_8127_;
                                                            phi_8128_ = _e4077_;
                                                        }
                                                        let _e4079_ = phi_8128_;
                                                        phi_8129_ = _e4079_;
                                                    }
                                                    let _e4089_ = phi_8129_;
                                                    switch bitcast<i32>(_e4058_) {
                                                        case 0: {
                                                            phi_8140_ = _e162_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8140_ = _e162_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8140_ = _e162_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8140_ = _e162_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4096_ = phi_8140_;
                                                    let _e4097_ = bitcast<u32>(_e4096_);
                                                    let _e4098_ = (_e4097_ & 2139095040u);
                                                    let _e4099_ = (_e4098_ == 2139095040u);
                                                    if _e4099_ {
                                                        if ((_e4097_ & 2147483647u) > 2139095040u) {
                                                            phi_8206_ = 0f;
                                                        } else {
                                                            if ((_e4097_ & 2147483648u) == 0u) {
                                                                phi_8205_ = 8f;
                                                            } else {
                                                                phi_8205_ = 0f;
                                                            }
                                                            let _e4116_ = phi_8205_;
                                                            phi_8206_ = _e4116_;
                                                        }
                                                        let _e4118_ = phi_8206_;
                                                        phi_8265_ = _e4118_;
                                                    } else {
                                                        if (_e4096_ < 0f) {
                                                            phi_8264_ = 0f;
                                                        } else {
                                                            if (_e4096_ > 8f) {
                                                                phi_8263_ = 8f;
                                                            } else {
                                                                if _e4099_ {
                                                                    phi_8257_ = true;
                                                                } else {
                                                                    phi_8257_ = (_e4098_ == 0u);
                                                                }
                                                                let _e4104_ = phi_8257_;
                                                                phi_8263_ = bitcast<f32>(select(_e4097_, 0u, _e4104_));
                                                            }
                                                            let _e4108_ = phi_8263_;
                                                            phi_8264_ = _e4108_;
                                                        }
                                                        let _e4110_ = phi_8264_;
                                                        phi_8265_ = _e4110_;
                                                    }
                                                    let _e4120_ = phi_8265_;
                                                    switch bitcast<i32>(_e4058_) {
                                                        case 0: {
                                                            phi_8276_ = _e169_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8276_ = _e169_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8276_ = _e169_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8276_ = _e169_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4127_ = phi_8276_;
                                                    let _e4128_ = bitcast<u32>(_e4127_);
                                                    let _e4129_ = (_e4128_ & 2139095040u);
                                                    let _e4130_ = (_e4129_ == 2139095040u);
                                                    if _e4130_ {
                                                        if ((_e4128_ & 2147483647u) > 2139095040u) {
                                                            phi_8343_ = 0f;
                                                        } else {
                                                            if ((_e4128_ & 2147483648u) == 0u) {
                                                                phi_8342_ = 5f;
                                                            } else {
                                                                phi_8342_ = -5f;
                                                            }
                                                            let _e4147_ = phi_8342_;
                                                            phi_8343_ = _e4147_;
                                                        }
                                                        let _e4149_ = phi_8343_;
                                                        phi_8402_ = _e4149_;
                                                    } else {
                                                        if (_e4127_ < -5f) {
                                                            phi_8401_ = -5f;
                                                        } else {
                                                            if (_e4127_ > 5f) {
                                                                phi_8400_ = 5f;
                                                            } else {
                                                                if _e4130_ {
                                                                    phi_8394_ = true;
                                                                } else {
                                                                    phi_8394_ = (_e4129_ == 0u);
                                                                }
                                                                let _e4135_ = phi_8394_;
                                                                phi_8400_ = bitcast<f32>(select(_e4128_, 0u, _e4135_));
                                                            }
                                                            let _e4139_ = phi_8400_;
                                                            phi_8401_ = _e4139_;
                                                        }
                                                        let _e4141_ = phi_8401_;
                                                        phi_8402_ = _e4141_;
                                                    }
                                                    let _e4151_ = phi_8402_;
                                                    switch bitcast<i32>(_e4058_) {
                                                        case 0: {
                                                            phi_8413_ = _e176_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8413_ = _e176_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8413_ = _e176_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8413_ = _e176_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4158_ = phi_8413_;
                                                    let _e4159_ = bitcast<u32>(_e4158_);
                                                    let _e4160_ = (_e4159_ & 2139095040u);
                                                    let _e4161_ = (_e4160_ == 2139095040u);
                                                    if _e4161_ {
                                                        if ((_e4159_ & 2147483647u) > 2139095040u) {
                                                            phi_8480_ = 0f;
                                                        } else {
                                                            if ((_e4159_ & 2147483648u) == 0u) {
                                                                phi_8479_ = 5f;
                                                            } else {
                                                                phi_8479_ = -5f;
                                                            }
                                                            let _e4178_ = phi_8479_;
                                                            phi_8480_ = _e4178_;
                                                        }
                                                        let _e4180_ = phi_8480_;
                                                        phi_8539_ = _e4180_;
                                                    } else {
                                                        if (_e4158_ < -5f) {
                                                            phi_8538_ = -5f;
                                                        } else {
                                                            if (_e4158_ > 5f) {
                                                                phi_8537_ = 5f;
                                                            } else {
                                                                if _e4161_ {
                                                                    phi_8531_ = true;
                                                                } else {
                                                                    phi_8531_ = (_e4160_ == 0u);
                                                                }
                                                                let _e4166_ = phi_8531_;
                                                                phi_8537_ = bitcast<f32>(select(_e4159_, 0u, _e4166_));
                                                            }
                                                            let _e4170_ = phi_8537_;
                                                            phi_8538_ = _e4170_;
                                                        }
                                                        let _e4172_ = phi_8538_;
                                                        phi_8539_ = _e4172_;
                                                    }
                                                    let _e4182_ = phi_8539_;
                                                    switch bitcast<i32>(_e4058_) {
                                                        case 0: {
                                                            phi_8550_ = _e183_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8550_ = _e183_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8550_ = _e183_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8550_ = _e183_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4189_ = phi_8550_;
                                                    let _e4190_ = bitcast<u32>(_e4189_);
                                                    let _e4191_ = (_e4190_ & 2139095040u);
                                                    let _e4192_ = (_e4191_ == 2139095040u);
                                                    if _e4192_ {
                                                        if ((_e4190_ & 2147483647u) > 2139095040u) {
                                                            phi_8616_ = 0f;
                                                        } else {
                                                            if ((_e4190_ & 2147483648u) == 0u) {
                                                                phi_8615_ = 16f;
                                                            } else {
                                                                phi_8615_ = 0f;
                                                            }
                                                            let _e4209_ = phi_8615_;
                                                            phi_8616_ = _e4209_;
                                                        }
                                                        let _e4211_ = phi_8616_;
                                                        phi_8675_ = _e4211_;
                                                    } else {
                                                        if (_e4189_ < 0f) {
                                                            phi_8674_ = 0f;
                                                        } else {
                                                            if (_e4189_ > 16f) {
                                                                phi_8673_ = 16f;
                                                            } else {
                                                                if _e4192_ {
                                                                    phi_8667_ = true;
                                                                } else {
                                                                    phi_8667_ = (_e4191_ == 0u);
                                                                }
                                                                let _e4197_ = phi_8667_;
                                                                phi_8673_ = bitcast<f32>(select(_e4190_, 0u, _e4197_));
                                                            }
                                                            let _e4201_ = phi_8673_;
                                                            phi_8674_ = _e4201_;
                                                        }
                                                        let _e4203_ = phi_8674_;
                                                        phi_8675_ = _e4203_;
                                                    }
                                                    let _e4213_ = phi_8675_;
                                                    if _e3360_ {
                                                        switch bitcast<i32>(_e4058_) {
                                                            case 0: {
                                                                phi_8689_ = _e3957_.member.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_8689_ = _e3957_.member.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_8689_ = _e3957_.member.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_8689_ = _e3957_.member.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4220_ = phi_8689_;
                                                        let _e4221_ = bitcast<u32>(_e4220_);
                                                        let _e4222_ = (_e4221_ & 2139095040u);
                                                        if (_e4222_ == 2139095040u) {
                                                            phi_8700_ = true;
                                                        } else {
                                                            phi_8700_ = (_e4222_ == 0u);
                                                        }
                                                        let _e4226_ = phi_8700_;
                                                        phi_8706_ = bitcast<f32>(select(_e4221_, 0u, _e4226_));
                                                    } else {
                                                        phi_8706_ = 0f;
                                                    }
                                                    let _e4230_ = phi_8706_;
                                                    if _e3360_ {
                                                        if _e136_ {
                                                            phi_8740_ = f32();
                                                        } else {
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_8723_ = _e3957_.member_1_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_8723_ = _e3957_.member_1_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_8723_ = _e3957_.member_1_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_8723_ = _e3957_.member_1_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e4237_ = phi_8723_;
                                                            let _e4238_ = bitcast<u32>(_e4237_);
                                                            let _e4239_ = (_e4238_ & 2139095040u);
                                                            if (_e4239_ == 2139095040u) {
                                                                phi_8734_ = true;
                                                            } else {
                                                                phi_8734_ = (_e4239_ == 0u);
                                                            }
                                                            let _e4243_ = phi_8734_;
                                                            phi_8740_ = bitcast<f32>(select(_e4238_, 0u, _e4243_));
                                                        }
                                                        let _e4247_ = phi_8740_;
                                                        phi_8741_ = _e4247_;
                                                    } else {
                                                        phi_8741_ = f32();
                                                    }
                                                    let _e4249_ = phi_8741_;
                                                    let _e4251_ = select(_e4249_, 0f, select(true, _e136_, _e3360_));
                                                    if _e140_ {
                                                        if (_e4151_ == 0f) {
                                                            let _e4253_ = (_e4182_ == 0f);
                                                            if _e4253_ {
                                                                phi_8759_ = (_e4213_ == 0f);
                                                            } else {
                                                                phi_8759_ = bool();
                                                            }
                                                            let _e4256_ = phi_8759_;
                                                            phi_8761_ = _e4256_;
                                                            phi_8762_ = select(true, false, _e4253_);
                                                        } else {
                                                            phi_8761_ = bool();
                                                            phi_8762_ = true;
                                                        }
                                                        let _e4259_ = phi_8761_;
                                                        let _e4261_ = phi_8762_;
                                                        let _e4262_ = select(_e4259_, false, _e4261_);
                                                        if _e4262_ {
                                                            phi_15208_ = _e4034_;
                                                            phi_11552_ = vec4<f32>();
                                                            phi_11553_ = vec4<f32>();
                                                            phi_11554_ = vec4<f32>();
                                                            phi_11555_ = vec4<f32>();
                                                            phi_11556_ = vec4<f32>();
                                                            phi_11557_ = vec4<f32>();
                                                            phi_11558_ = vec4<f32>();
                                                            phi_11559_ = vec4<f32>();
                                                            phi_11560_ = vec4<f32>();
                                                            phi_11561_ = vec4<f32>();
                                                        } else {
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_8780_ = _e4032_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_8780_ = _e4032_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_8780_ = _e4032_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_8780_ = _e4032_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e4269_ = phi_8780_;
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_8791_ = _e4030_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_8791_ = _e4030_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_8791_ = _e4030_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_8791_ = _e4030_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e4276_ = phi_8791_;
                                                            let _e4277_ = bitcast<u32>(_e4269_);
                                                            let _e4278_ = (_e4277_ & 2139095040u);
                                                            let _e4279_ = (_e4278_ == 2139095040u);
                                                            if _e4279_ {
                                                                if ((_e4277_ & 2147483647u) > 2139095040u) {
                                                                    phi_8858_ = 0f;
                                                                } else {
                                                                    if ((_e4277_ & 2147483648u) == 0u) {
                                                                        phi_8857_ = 64f;
                                                                    } else {
                                                                        phi_8857_ = -64f;
                                                                    }
                                                                    let _e4296_ = phi_8857_;
                                                                    phi_8858_ = _e4296_;
                                                                }
                                                                let _e4298_ = phi_8858_;
                                                                phi_8917_ = _e4298_;
                                                            } else {
                                                                if (_e4269_ < -64f) {
                                                                    phi_8916_ = -64f;
                                                                } else {
                                                                    if (_e4269_ > 64f) {
                                                                        phi_8915_ = 64f;
                                                                    } else {
                                                                        if _e4279_ {
                                                                            phi_8909_ = true;
                                                                        } else {
                                                                            phi_8909_ = (_e4278_ == 0u);
                                                                        }
                                                                        let _e4284_ = phi_8909_;
                                                                        phi_8915_ = bitcast<f32>(select(_e4277_, 0u, _e4284_));
                                                                    }
                                                                    let _e4288_ = phi_8915_;
                                                                    phi_8916_ = _e4288_;
                                                                }
                                                                let _e4290_ = phi_8916_;
                                                                phi_8917_ = _e4290_;
                                                            }
                                                            let _e4300_ = phi_8917_;
                                                            let _e4301_ = bitcast<u32>(_e4276_);
                                                            let _e4302_ = (_e4301_ & 2139095040u);
                                                            let _e4303_ = (_e4302_ == 2139095040u);
                                                            if _e4303_ {
                                                                if ((_e4301_ & 2147483647u) > 2139095040u) {
                                                                    phi_8984_ = 0f;
                                                                } else {
                                                                    if ((_e4301_ & 2147483648u) == 0u) {
                                                                        phi_8983_ = 64f;
                                                                    } else {
                                                                        phi_8983_ = -64f;
                                                                    }
                                                                    let _e4320_ = phi_8983_;
                                                                    phi_8984_ = _e4320_;
                                                                }
                                                                let _e4322_ = phi_8984_;
                                                                phi_9043_ = _e4322_;
                                                            } else {
                                                                if (_e4276_ < -64f) {
                                                                    phi_9042_ = -64f;
                                                                } else {
                                                                    if (_e4276_ > 64f) {
                                                                        phi_9041_ = 64f;
                                                                    } else {
                                                                        if _e4303_ {
                                                                            phi_9035_ = true;
                                                                        } else {
                                                                            phi_9035_ = (_e4302_ == 0u);
                                                                        }
                                                                        let _e4308_ = phi_9035_;
                                                                        phi_9041_ = bitcast<f32>(select(_e4301_, 0u, _e4308_));
                                                                    }
                                                                    let _e4312_ = phi_9041_;
                                                                    phi_9042_ = _e4312_;
                                                                }
                                                                let _e4314_ = phi_9042_;
                                                                phi_9043_ = _e4314_;
                                                            }
                                                            let _e4324_ = phi_9043_;
                                                            let _e4327_ = ((_e4151_ * _e4300_) + (_e4182_ * _e4324_));
                                                            let _e4329_ = select(-5f, _e4327_, (_e4327_ >= -5f));
                                                            let _e4331_ = select(5f, _e4329_, (_e4329_ <= 5f));
                                                            let _e4333_ = bitcast<u32>((_e4331_ + 12582912f));
                                                            let _e4337_ = (_e4331_ - f32((bitcast<i32>(_e4333_) - 1262485504i)));
                                                            let _e4353_ = (_e4089_ * (bitcast<f32>(((_e4333_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e4337_)) * _e4337_)) * _e4337_)) * _e4337_)) * _e4337_))));
                                                            let _e4354_ = bitcast<u32>(_e4353_);
                                                            let _e4355_ = (_e4354_ & 2139095040u);
                                                            let _e4356_ = (_e4355_ == 2139095040u);
                                                            if _e4356_ {
                                                                if ((_e4354_ & 2147483647u) > 2139095040u) {
                                                                    phi_9151_ = 0.00001f;
                                                                } else {
                                                                    if ((_e4354_ & 2147483648u) == 0u) {
                                                                        phi_9150_ = 64f;
                                                                    } else {
                                                                        phi_9150_ = 0.00001f;
                                                                    }
                                                                    let _e4373_ = phi_9150_;
                                                                    phi_9151_ = _e4373_;
                                                                }
                                                                let _e4375_ = phi_9151_;
                                                                phi_9210_ = _e4375_;
                                                            } else {
                                                                if (_e4353_ < 0.00001f) {
                                                                    phi_9209_ = 0.00001f;
                                                                } else {
                                                                    if (_e4353_ > 64f) {
                                                                        phi_9208_ = 64f;
                                                                    } else {
                                                                        if _e4356_ {
                                                                            phi_9202_ = true;
                                                                        } else {
                                                                            phi_9202_ = (_e4355_ == 0u);
                                                                        }
                                                                        let _e4361_ = phi_9202_;
                                                                        phi_9208_ = bitcast<f32>(select(_e4354_, 0u, _e4361_));
                                                                    }
                                                                    let _e4365_ = phi_9208_;
                                                                    phi_9209_ = _e4365_;
                                                                }
                                                                let _e4367_ = phi_9209_;
                                                                phi_9210_ = _e4367_;
                                                            }
                                                            let _e4377_ = phi_9210_;
                                                            let _e4381_ = (_e4120_ + (_e4213_ * select(0f, _e4300_, (_e4300_ > 0f))));
                                                            let _e4382_ = bitcast<u32>(_e4381_);
                                                            let _e4383_ = (_e4382_ & 2139095040u);
                                                            let _e4384_ = (_e4383_ == 2139095040u);
                                                            if _e4384_ {
                                                                if ((_e4382_ & 2147483647u) > 2139095040u) {
                                                                    phi_9287_ = 0f;
                                                                } else {
                                                                    if ((_e4382_ & 2147483648u) == 0u) {
                                                                        phi_9286_ = 64f;
                                                                    } else {
                                                                        phi_9286_ = 0f;
                                                                    }
                                                                    let _e4401_ = phi_9286_;
                                                                    phi_9287_ = _e4401_;
                                                                }
                                                                let _e4403_ = phi_9287_;
                                                                phi_9346_ = _e4403_;
                                                            } else {
                                                                if (_e4381_ < 0f) {
                                                                    phi_9345_ = 0f;
                                                                } else {
                                                                    if (_e4381_ > 64f) {
                                                                        phi_9344_ = 64f;
                                                                    } else {
                                                                        if _e4384_ {
                                                                            phi_9338_ = true;
                                                                        } else {
                                                                            phi_9338_ = (_e4383_ == 0u);
                                                                        }
                                                                        let _e4389_ = phi_9338_;
                                                                        phi_9344_ = bitcast<f32>(select(_e4382_, 0u, _e4389_));
                                                                    }
                                                                    let _e4393_ = phi_9344_;
                                                                    phi_9345_ = _e4393_;
                                                                }
                                                                let _e4395_ = phi_9345_;
                                                                phi_9346_ = _e4395_;
                                                            }
                                                            let _e4405_ = phi_9346_;
                                                            let _e4408_ = (1f + (_e4377_ * (_e4377_ + _e4405_)));
                                                            let _e4411_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4408_)));
                                                            let _e4415_ = (_e4411_ + (_e4411_ * (1f - (_e4408_ * _e4411_))));
                                                            let _e4419_ = (_e4415_ + (_e4415_ * (1f - (_e4408_ * _e4415_))));
                                                            let _e4420_ = (_e4377_ * _e4419_);
                                                            let _e4421_ = (_e4377_ * _e4420_);
                                                            if _e3360_ {
                                                                let _e4422_ = (_e4420_ + _e4420_);
                                                                let _e4423_ = (_e4421_ + _e4421_);
                                                                phi_9376_ = type_23_(((_e4419_ + _e4419_) - 1f), -(_e4422_), _e4422_, (1f - _e4423_), (_e4422_ * _e4230_), (_e4423_ * _e4230_));
                                                            } else {
                                                                phi_9376_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e4432_ = phi_9376_;
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_9387_ = _e4042_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_9387_ = _e4042_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_9387_ = _e4042_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_9387_ = _e4042_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e4439_ = phi_9387_;
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_9398_ = _e4040_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_9398_ = _e4040_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_9398_ = _e4040_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_9398_ = _e4040_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e4446_ = phi_9398_;
                                                            let _e4448_ = (_e111_ & 255u);
                                                            let _e4450_ = (_e4448_ >> bitcast<u32>(1i));
                                                            let _e4452_ = ((_e4448_ & 1u) != 0u);
                                                            if _e4452_ {
                                                            } else {
                                                                let _e4453_ = (_e4450_ & 127u);
                                                                if (_e4453_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4453_] = _e4432_.member;
                                                                let _e4458_ = (128u + _e4453_);
                                                                if (_e4458_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4458_] = _e4432_.member_1_;
                                                                let _e4462_ = (256u + _e4453_);
                                                                if (_e4462_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4462_] = _e4432_.member_2_;
                                                                let _e4466_ = (384u + _e4453_);
                                                                if (_e4466_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4466_] = _e4432_.member_3_;
                                                                let _e4470_ = (512u + _e4453_);
                                                                if (_e4470_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4470_] = _e4432_.member_4_;
                                                                let _e4474_ = (640u + _e4453_);
                                                                if (_e4474_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4474_] = _e4432_.member_5_;
                                                            }
                                                            workgroupBarrier();
                                                            if _e4452_ {
                                                                let _e4477_ = (_e4450_ & 127u);
                                                                if (_e4477_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4480_ = scan_scratch[_e4477_];
                                                                let _e4481_ = (128u + _e4477_);
                                                                if (_e4481_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4484_ = scan_scratch[_e4481_];
                                                                let _e4485_ = (256u + _e4477_);
                                                                if (_e4485_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4488_ = scan_scratch[_e4485_];
                                                                let _e4489_ = (384u + _e4477_);
                                                                if (_e4489_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4492_ = scan_scratch[_e4489_];
                                                                let _e4493_ = (512u + _e4477_);
                                                                if (_e4493_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4496_ = scan_scratch[_e4493_];
                                                                let _e4497_ = (640u + _e4477_);
                                                                if (_e4497_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4500_ = scan_scratch[_e4497_];
                                                                phi_9544_ = type_23_(((_e4432_.member * _e4480_) + (_e4432_.member_1_ * _e4488_)), ((_e4432_.member * _e4484_) + (_e4432_.member_1_ * _e4492_)), ((_e4432_.member_2_ * _e4480_) + (_e4432_.member_3_ * _e4488_)), ((_e4432_.member_2_ * _e4484_) + (_e4432_.member_3_ * _e4492_)), (((_e4432_.member * _e4496_) + (_e4432_.member_1_ * _e4500_)) + _e4432_.member_4_), (((_e4432_.member_2_ * _e4496_) + (_e4432_.member_3_ * _e4500_)) + _e4432_.member_5_));
                                                                phi_9545_ = type_23_(_e4480_, _e4484_, _e4488_, _e4492_, _e4496_, _e4500_);
                                                            } else {
                                                                phi_9544_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                phi_9545_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e4530_ = phi_9544_;
                                                            let _e4532_ = phi_9545_;
                                                            workgroupBarrier();
                                                            if _e4452_ {
                                                                let _e4533_ = (_e4450_ & 127u);
                                                                if (_e4533_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4533_] = _e4530_.member;
                                                                let _e4538_ = (128u + _e4533_);
                                                                if (_e4538_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4538_] = _e4530_.member_1_;
                                                                let _e4542_ = (256u + _e4533_);
                                                                if (_e4542_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4542_] = _e4530_.member_2_;
                                                                let _e4546_ = (384u + _e4533_);
                                                                if (_e4546_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4546_] = _e4530_.member_3_;
                                                                let _e4550_ = (512u + _e4533_);
                                                                if (_e4550_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4550_] = _e4530_.member_4_;
                                                                let _e4554_ = (640u + _e4533_);
                                                                if (_e4554_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4554_] = _e4530_.member_5_;
                                                            }
                                                            workgroupBarrier();
                                                            let _e4557_ = (_e4448_ < 128u);
                                                            if _e4557_ {
                                                                let _e4558_ = (_e4448_ & 127u);
                                                                if (_e4558_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4561_ = scan_scratch[_e4558_];
                                                                let _e4562_ = (128u + _e4558_);
                                                                if (_e4562_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4565_ = scan_scratch[_e4562_];
                                                                let _e4566_ = (256u + _e4558_);
                                                                if (_e4566_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4569_ = scan_scratch[_e4566_];
                                                                let _e4570_ = (384u + _e4558_);
                                                                if (_e4570_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4573_ = scan_scratch[_e4570_];
                                                                let _e4574_ = (512u + _e4558_);
                                                                if (_e4574_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4577_ = scan_scratch[_e4574_];
                                                                let _e4578_ = (640u + _e4558_);
                                                                if (_e4578_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4581_ = scan_scratch[_e4578_];
                                                                phi_9651_ = type_23_(_e4561_, _e4565_, _e4569_, _e4573_, _e4577_, _e4581_);
                                                            } else {
                                                                phi_9651_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e4584_ = phi_9651_;
                                                            phi_9653_ = 1u;
                                                            phi_9656_ = _e4584_;
                                                            loop {
                                                                let _e4586_ = phi_9653_;
                                                                let _e4588_ = phi_9656_;
                                                                let _e4589_ = (_e4586_ < 128u);
                                                                if _e4589_ {
                                                                    if _e4557_ {
                                                                        let _e4590_ = (_e4448_ >= _e4586_);
                                                                        if _e4590_ {
                                                                            let _e4592_ = ((_e4448_ - _e4586_) & 127u);
                                                                            if (_e4592_ < 1024u) {
                                                                            } else {
                                                                                phi_14759_ = true;
                                                                                break;
                                                                            }
                                                                            let _e4595_ = scan_scratch[_e4592_];
                                                                            let _e4596_ = (128u + _e4592_);
                                                                            if (_e4596_ < 1024u) {
                                                                            } else {
                                                                                phi_14759_ = true;
                                                                                break;
                                                                            }
                                                                            let _e4599_ = scan_scratch[_e4596_];
                                                                            let _e4600_ = (256u + _e4592_);
                                                                            if (_e4600_ < 1024u) {
                                                                            } else {
                                                                                phi_14759_ = true;
                                                                                break;
                                                                            }
                                                                            let _e4603_ = scan_scratch[_e4600_];
                                                                            let _e4604_ = (384u + _e4592_);
                                                                            if (_e4604_ < 1024u) {
                                                                            } else {
                                                                                phi_14759_ = true;
                                                                                break;
                                                                            }
                                                                            let _e4607_ = scan_scratch[_e4604_];
                                                                            let _e4608_ = (512u + _e4592_);
                                                                            if (_e4608_ < 1024u) {
                                                                            } else {
                                                                                phi_14759_ = true;
                                                                                break;
                                                                            }
                                                                            let _e4611_ = scan_scratch[_e4608_];
                                                                            let _e4612_ = (640u + _e4592_);
                                                                            if (_e4612_ < 1024u) {
                                                                            } else {
                                                                                phi_14759_ = true;
                                                                                break;
                                                                            }
                                                                            let _e4615_ = scan_scratch[_e4612_];
                                                                            phi_9756_ = type_23_(((_e4588_.member * _e4595_) + (_e4588_.member_1_ * _e4603_)), ((_e4588_.member * _e4599_) + (_e4588_.member_1_ * _e4607_)), ((_e4588_.member_2_ * _e4595_) + (_e4588_.member_3_ * _e4603_)), ((_e4588_.member_2_ * _e4599_) + (_e4588_.member_3_ * _e4607_)), (((_e4588_.member * _e4611_) + (_e4588_.member_1_ * _e4615_)) + _e4588_.member_4_), (((_e4588_.member_2_ * _e4611_) + (_e4588_.member_3_ * _e4615_)) + _e4588_.member_5_));
                                                                        } else {
                                                                            phi_9756_ = type_23_();
                                                                        }
                                                                        let _e4644_ = phi_9756_;
                                                                        phi_9758_ = _e4644_;
                                                                        phi_9759_ = select(true, false, _e4590_);
                                                                    } else {
                                                                        phi_9758_ = type_23_();
                                                                        phi_9759_ = true;
                                                                    }
                                                                    let _e4647_ = phi_9758_;
                                                                    let _e4649_ = phi_9759_;
                                                                    if _e4649_ {
                                                                        phi_9763_ = _e4588_;
                                                                    } else {
                                                                        phi_9763_ = _e4647_;
                                                                    }
                                                                    let _e4651_ = phi_9763_;
                                                                    workgroupBarrier();
                                                                    if _e4557_ {
                                                                        let _e4652_ = (_e4448_ & 127u);
                                                                        if (_e4652_ < 1024u) {
                                                                        } else {
                                                                            phi_14759_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e4652_] = _e4651_.member;
                                                                        let _e4657_ = (128u + _e4652_);
                                                                        if (_e4657_ < 1024u) {
                                                                        } else {
                                                                            phi_14759_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e4657_] = _e4651_.member_1_;
                                                                        let _e4661_ = (256u + _e4652_);
                                                                        if (_e4661_ < 1024u) {
                                                                        } else {
                                                                            phi_14759_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e4661_] = _e4651_.member_2_;
                                                                        let _e4665_ = (384u + _e4652_);
                                                                        if (_e4665_ < 1024u) {
                                                                        } else {
                                                                            phi_14759_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e4665_] = _e4651_.member_3_;
                                                                        let _e4669_ = (512u + _e4652_);
                                                                        if (_e4669_ < 1024u) {
                                                                        } else {
                                                                            phi_14759_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e4669_] = _e4651_.member_4_;
                                                                        let _e4673_ = (640u + _e4652_);
                                                                        if (_e4673_ < 1024u) {
                                                                        } else {
                                                                            phi_14759_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e4673_] = _e4651_.member_5_;
                                                                        phi_9816_ = _e4651_;
                                                                    } else {
                                                                        phi_9816_ = _e4588_;
                                                                    }
                                                                    let _e4677_ = phi_9816_;
                                                                    workgroupBarrier();
                                                                    phi_9654_ = (_e4586_ << bitcast<u32>(1i));
                                                                    phi_9657_ = _e4677_;
                                                                } else {
                                                                    phi_9654_ = u32();
                                                                    phi_9657_ = type_23_();
                                                                }
                                                                let _e4681_ = phi_9654_;
                                                                let _e4683_ = phi_9657_;
                                                                phi_9653_ = _e4681_;
                                                                phi_9656_ = _e4683_;
                                                                phi_14759_ = _e4034_;
                                                                if !(_e4589_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e4686_ = phi_14759_;
                                                            phi_15243_ = _e4686_;
                                                            if _e4686_ {
                                                                break;
                                                            }
                                                            let _e4687_ = (_e4450_ == 0u);
                                                            if _e4687_ {
                                                                phi_9880_ = array<f32, 2>(_e4439_, _e4446_);
                                                            } else {
                                                                let _e4689_ = ((_e4450_ - 1u) & 127u);
                                                                if (_e4689_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4692_ = scan_scratch[_e4689_];
                                                                let _e4693_ = (128u + _e4689_);
                                                                if (_e4693_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4696_ = scan_scratch[_e4693_];
                                                                let _e4697_ = (256u + _e4689_);
                                                                if (_e4697_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4700_ = scan_scratch[_e4697_];
                                                                let _e4701_ = (384u + _e4689_);
                                                                if (_e4701_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4704_ = scan_scratch[_e4701_];
                                                                let _e4705_ = (512u + _e4689_);
                                                                if (_e4705_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4708_ = scan_scratch[_e4705_];
                                                                let _e4709_ = (640u + _e4689_);
                                                                if (_e4709_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e4712_ = scan_scratch[_e4709_];
                                                                phi_9880_ = array<f32, 2>((((_e4692_ * _e4439_) + (_e4696_ * _e4446_)) + _e4708_), (((_e4700_ * _e4439_) + (_e4704_ * _e4446_)) + _e4712_));
                                                            }
                                                            let _e4723_ = phi_9880_;
                                                            if _e4452_ {
                                                                phi_9903_ = array<f32, 2>((((_e4532_.member * _e4723_[0]) + (_e4532_.member_1_ * _e4723_[1])) + _e4532_.member_4_), (((_e4532_.member_2_ * _e4723_[0]) + (_e4532_.member_3_ * _e4723_[1])) + _e4532_.member_5_));
                                                            } else {
                                                                phi_9903_ = _e4723_;
                                                            }
                                                            let _e4742_ = phi_9903_;
                                                            workgroupBarrier();
                                                            let _e4743_ = (_e3366_ == 0u);
                                                            if _e4743_ {
                                                                phi_9962_ = 0u;
                                                            } else {
                                                                if (_e3366_ <= 256u) {
                                                                    phi_9961_ = (_e3366_ - 1u);
                                                                } else {
                                                                    phi_9961_ = 255u;
                                                                }
                                                                let _e4747_ = phi_9961_;
                                                                phi_9962_ = _e4747_;
                                                            }
                                                            let _e4749_ = phi_9962_;
                                                            if _e4743_ {
                                                                if (_e4448_ == 0u) {
                                                                    scan_scratch[0] = _e4439_;
                                                                    scan_scratch[1] = _e4446_;
                                                                }
                                                            } else {
                                                                if (_e4448_ == _e4749_) {
                                                                    let _e4767_ = bitcast<u32>((((_e4432_.member * _e4742_[0]) + (_e4432_.member_1_ * _e4742_[1])) + _e4432_.member_4_));
                                                                    let _e4768_ = (_e4767_ & 2139095040u);
                                                                    if (_e4768_ == 2139095040u) {
                                                                        phi_10005_ = true;
                                                                    } else {
                                                                        phi_10005_ = (_e4768_ == 0u);
                                                                    }
                                                                    let _e4772_ = phi_10005_;
                                                                    scan_scratch[0] = bitcast<f32>(select(_e4767_, 0u, _e4772_));
                                                                    let _e4776_ = bitcast<u32>((((_e4432_.member_2_ * _e4742_[0]) + (_e4432_.member_3_ * _e4742_[1])) + _e4432_.member_5_));
                                                                    let _e4777_ = (_e4776_ & 2139095040u);
                                                                    if (_e4777_ == 2139095040u) {
                                                                        phi_10022_ = true;
                                                                    } else {
                                                                        phi_10022_ = (_e4777_ == 0u);
                                                                    }
                                                                    let _e4781_ = phi_10022_;
                                                                    scan_scratch[1] = bitcast<f32>(select(_e4776_, 0u, _e4781_));
                                                                }
                                                            }
                                                            workgroupBarrier();
                                                            let _e4789_ = scan_scratch[0];
                                                            let _e4791_ = scan_scratch[1];
                                                            workgroupBarrier();
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_10043_ = vec4<f32>(_e4789_, _e4042_.y, _e4042_.z, _e4042_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_10043_ = vec4<f32>(_e4042_.x, _e4789_, _e4042_.z, _e4042_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_10043_ = vec4<f32>(_e4042_.x, _e4042_.y, _e4789_, _e4042_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_10043_ = vec4<f32>(_e4042_.x, _e4042_.y, _e4042_.z, _e4789_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e4814_ = phi_10043_;
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_10054_ = vec4<f32>(_e4791_, _e4040_.y, _e4040_.z, _e4040_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_10054_ = vec4<f32>(_e4040_.x, _e4791_, _e4040_.z, _e4040_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_10054_ = vec4<f32>(_e4040_.x, _e4040_.y, _e4791_, _e4040_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_10054_ = vec4<f32>(_e4040_.x, _e4040_.y, _e4040_.z, _e4791_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e4837_ = phi_10054_;
                                                            if _e3360_ {
                                                                let _e4839_ = (_e4230_ - _e4742_[1]);
                                                                let _e4843_ = ((_e4419_ * _e4742_[0]) + (_e4420_ * _e4839_));
                                                                let _e4847_ = ((_e4742_[1] + (_e4420_ * _e4742_[0])) + (_e4421_ * _e4839_));
                                                                let _e4851_ = bitcast<u32>(_e4847_);
                                                                let _e4852_ = (_e4851_ & 2139095040u);
                                                                if (_e4852_ == 2139095040u) {
                                                                    phi_10083_ = true;
                                                                } else {
                                                                    phi_10083_ = (_e4852_ == 0u);
                                                                }
                                                                let _e4856_ = phi_10083_;
                                                                let _e4858_ = bitcast<f32>(select(_e4851_, 0u, _e4856_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_10099_ = vec4<f32>(_e4858_, _e4054_.y, _e4054_.z, _e4054_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_10099_ = vec4<f32>(_e4054_.x, _e4858_, _e4054_.z, _e4054_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_10099_ = vec4<f32>(_e4054_.x, _e4054_.y, _e4858_, _e4054_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_10099_ = vec4<f32>(_e4054_.x, _e4054_.y, _e4054_.z, _e4858_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e4881_ = phi_10099_;
                                                                let _e4882_ = bitcast<u32>(_e4843_);
                                                                let _e4883_ = (_e4882_ & 2139095040u);
                                                                if (_e4883_ == 2139095040u) {
                                                                    phi_10110_ = true;
                                                                } else {
                                                                    phi_10110_ = (_e4883_ == 0u);
                                                                }
                                                                let _e4887_ = phi_10110_;
                                                                let _e4889_ = bitcast<f32>(select(_e4882_, 0u, _e4887_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_10126_ = vec4<f32>(_e4889_, _e4052_.y, _e4052_.z, _e4052_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_10126_ = vec4<f32>(_e4052_.x, _e4889_, _e4052_.z, _e4052_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_10126_ = vec4<f32>(_e4052_.x, _e4052_.y, _e4889_, _e4052_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_10126_ = vec4<f32>(_e4052_.x, _e4052_.y, _e4052_.z, _e4889_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e4912_ = phi_10126_;
                                                                let _e4913_ = bitcast<u32>(((_e4230_ - (_e4405_ * _e4843_)) - _e4847_));
                                                                let _e4914_ = (_e4913_ & 2139095040u);
                                                                if (_e4914_ == 2139095040u) {
                                                                    phi_10137_ = true;
                                                                } else {
                                                                    phi_10137_ = (_e4914_ == 0u);
                                                                }
                                                                let _e4918_ = phi_10137_;
                                                                let _e4920_ = bitcast<f32>(select(_e4913_, 0u, _e4918_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_10153_ = vec4<f32>(_e4920_, _e4050_.y, _e4050_.z, _e4050_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_10153_ = vec4<f32>(_e4050_.x, _e4920_, _e4050_.z, _e4050_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_10153_ = vec4<f32>(_e4050_.x, _e4050_.y, _e4920_, _e4050_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_10153_ = vec4<f32>(_e4050_.x, _e4050_.y, _e4050_.z, _e4920_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e4943_ = phi_10153_;
                                                                phi_10154_ = _e4943_;
                                                                phi_10155_ = _e4912_;
                                                                phi_10156_ = _e4881_;
                                                            } else {
                                                                phi_10154_ = _e4050_;
                                                                phi_10155_ = _e4052_;
                                                                phi_10156_ = _e4054_;
                                                            }
                                                            let _e4945_ = phi_10154_;
                                                            let _e4947_ = phi_10155_;
                                                            let _e4949_ = phi_10156_;
                                                            if _e136_ {
                                                                phi_15209_ = _e4686_;
                                                                phi_11547_ = _e4036_;
                                                                phi_11548_ = _e4038_;
                                                                phi_11549_ = _e4044_;
                                                                phi_11550_ = _e4046_;
                                                                phi_11551_ = _e4048_;
                                                            } else {
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_10170_ = _e4031_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_10170_ = _e4031_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_10170_ = _e4031_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_10170_ = _e4031_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e4956_ = phi_10170_;
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_10181_ = _e4029_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_10181_ = _e4029_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_10181_ = _e4029_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_10181_ = _e4029_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e4963_ = phi_10181_;
                                                                let _e4964_ = bitcast<u32>(_e4956_);
                                                                let _e4965_ = (_e4964_ & 2139095040u);
                                                                let _e4966_ = (_e4965_ == 2139095040u);
                                                                if _e4966_ {
                                                                    if ((_e4964_ & 2147483647u) > 2139095040u) {
                                                                        phi_10248_ = 0f;
                                                                    } else {
                                                                        if ((_e4964_ & 2147483648u) == 0u) {
                                                                            phi_10247_ = 64f;
                                                                        } else {
                                                                            phi_10247_ = -64f;
                                                                        }
                                                                        let _e4983_ = phi_10247_;
                                                                        phi_10248_ = _e4983_;
                                                                    }
                                                                    let _e4985_ = phi_10248_;
                                                                    phi_10307_ = _e4985_;
                                                                } else {
                                                                    if (_e4956_ < -64f) {
                                                                        phi_10306_ = -64f;
                                                                    } else {
                                                                        if (_e4956_ > 64f) {
                                                                            phi_10305_ = 64f;
                                                                        } else {
                                                                            if _e4966_ {
                                                                                phi_10299_ = true;
                                                                            } else {
                                                                                phi_10299_ = (_e4965_ == 0u);
                                                                            }
                                                                            let _e4971_ = phi_10299_;
                                                                            phi_10305_ = bitcast<f32>(select(_e4964_, 0u, _e4971_));
                                                                        }
                                                                        let _e4975_ = phi_10305_;
                                                                        phi_10306_ = _e4975_;
                                                                    }
                                                                    let _e4977_ = phi_10306_;
                                                                    phi_10307_ = _e4977_;
                                                                }
                                                                let _e4987_ = phi_10307_;
                                                                let _e4988_ = bitcast<u32>(_e4963_);
                                                                let _e4989_ = (_e4988_ & 2139095040u);
                                                                let _e4990_ = (_e4989_ == 2139095040u);
                                                                if _e4990_ {
                                                                    if ((_e4988_ & 2147483647u) > 2139095040u) {
                                                                        phi_10374_ = 0f;
                                                                    } else {
                                                                        if ((_e4988_ & 2147483648u) == 0u) {
                                                                            phi_10373_ = 64f;
                                                                        } else {
                                                                            phi_10373_ = -64f;
                                                                        }
                                                                        let _e5007_ = phi_10373_;
                                                                        phi_10374_ = _e5007_;
                                                                    }
                                                                    let _e5009_ = phi_10374_;
                                                                    phi_10433_ = _e5009_;
                                                                } else {
                                                                    if (_e4963_ < -64f) {
                                                                        phi_10432_ = -64f;
                                                                    } else {
                                                                        if (_e4963_ > 64f) {
                                                                            phi_10431_ = 64f;
                                                                        } else {
                                                                            if _e4990_ {
                                                                                phi_10425_ = true;
                                                                            } else {
                                                                                phi_10425_ = (_e4989_ == 0u);
                                                                            }
                                                                            let _e4995_ = phi_10425_;
                                                                            phi_10431_ = bitcast<f32>(select(_e4988_, 0u, _e4995_));
                                                                        }
                                                                        let _e4999_ = phi_10431_;
                                                                        phi_10432_ = _e4999_;
                                                                    }
                                                                    let _e5001_ = phi_10432_;
                                                                    phi_10433_ = _e5001_;
                                                                }
                                                                let _e5011_ = phi_10433_;
                                                                let _e5014_ = ((_e4151_ * _e4987_) + (_e4182_ * _e5011_));
                                                                let _e5016_ = select(-5f, _e5014_, (_e5014_ >= -5f));
                                                                let _e5018_ = select(5f, _e5016_, (_e5016_ <= 5f));
                                                                let _e5020_ = bitcast<u32>((_e5018_ + 12582912f));
                                                                let _e5024_ = (_e5018_ - f32((bitcast<i32>(_e5020_) - 1262485504i)));
                                                                let _e5040_ = (_e4089_ * (bitcast<f32>(((_e5020_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e5024_)) * _e5024_)) * _e5024_)) * _e5024_)) * _e5024_))));
                                                                let _e5041_ = bitcast<u32>(_e5040_);
                                                                let _e5042_ = (_e5041_ & 2139095040u);
                                                                let _e5043_ = (_e5042_ == 2139095040u);
                                                                if _e5043_ {
                                                                    if ((_e5041_ & 2147483647u) > 2139095040u) {
                                                                        phi_10541_ = 0.00001f;
                                                                    } else {
                                                                        if ((_e5041_ & 2147483648u) == 0u) {
                                                                            phi_10540_ = 64f;
                                                                        } else {
                                                                            phi_10540_ = 0.00001f;
                                                                        }
                                                                        let _e5060_ = phi_10540_;
                                                                        phi_10541_ = _e5060_;
                                                                    }
                                                                    let _e5062_ = phi_10541_;
                                                                    phi_10600_ = _e5062_;
                                                                } else {
                                                                    if (_e5040_ < 0.00001f) {
                                                                        phi_10599_ = 0.00001f;
                                                                    } else {
                                                                        if (_e5040_ > 64f) {
                                                                            phi_10598_ = 64f;
                                                                        } else {
                                                                            if _e5043_ {
                                                                                phi_10592_ = true;
                                                                            } else {
                                                                                phi_10592_ = (_e5042_ == 0u);
                                                                            }
                                                                            let _e5048_ = phi_10592_;
                                                                            phi_10598_ = bitcast<f32>(select(_e5041_, 0u, _e5048_));
                                                                        }
                                                                        let _e5052_ = phi_10598_;
                                                                        phi_10599_ = _e5052_;
                                                                    }
                                                                    let _e5054_ = phi_10599_;
                                                                    phi_10600_ = _e5054_;
                                                                }
                                                                let _e5064_ = phi_10600_;
                                                                let _e5068_ = (_e4120_ + (_e4213_ * select(0f, _e4987_, (_e4987_ > 0f))));
                                                                let _e5069_ = bitcast<u32>(_e5068_);
                                                                let _e5070_ = (_e5069_ & 2139095040u);
                                                                let _e5071_ = (_e5070_ == 2139095040u);
                                                                if _e5071_ {
                                                                    if ((_e5069_ & 2147483647u) > 2139095040u) {
                                                                        phi_10677_ = 0f;
                                                                    } else {
                                                                        if ((_e5069_ & 2147483648u) == 0u) {
                                                                            phi_10676_ = 64f;
                                                                        } else {
                                                                            phi_10676_ = 0f;
                                                                        }
                                                                        let _e5088_ = phi_10676_;
                                                                        phi_10677_ = _e5088_;
                                                                    }
                                                                    let _e5090_ = phi_10677_;
                                                                    phi_10736_ = _e5090_;
                                                                } else {
                                                                    if (_e5068_ < 0f) {
                                                                        phi_10735_ = 0f;
                                                                    } else {
                                                                        if (_e5068_ > 64f) {
                                                                            phi_10734_ = 64f;
                                                                        } else {
                                                                            if _e5071_ {
                                                                                phi_10728_ = true;
                                                                            } else {
                                                                                phi_10728_ = (_e5070_ == 0u);
                                                                            }
                                                                            let _e5076_ = phi_10728_;
                                                                            phi_10734_ = bitcast<f32>(select(_e5069_, 0u, _e5076_));
                                                                        }
                                                                        let _e5080_ = phi_10734_;
                                                                        phi_10735_ = _e5080_;
                                                                    }
                                                                    let _e5082_ = phi_10735_;
                                                                    phi_10736_ = _e5082_;
                                                                }
                                                                let _e5092_ = phi_10736_;
                                                                let _e5095_ = (1f + (_e5064_ * (_e5064_ + _e5092_)));
                                                                let _e5098_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5095_)));
                                                                let _e5102_ = (_e5098_ + (_e5098_ * (1f - (_e5095_ * _e5098_))));
                                                                let _e5106_ = (_e5102_ + (_e5102_ * (1f - (_e5095_ * _e5102_))));
                                                                let _e5107_ = (_e5064_ * _e5106_);
                                                                let _e5108_ = (_e5064_ * _e5107_);
                                                                if _e3360_ {
                                                                    let _e5109_ = (_e5107_ + _e5107_);
                                                                    let _e5110_ = (_e5108_ + _e5108_);
                                                                    phi_10766_ = type_23_(((_e5106_ + _e5106_) - 1f), -(_e5109_), _e5109_, (1f - _e5110_), (_e5109_ * _e4251_), (_e5110_ * _e4251_));
                                                                } else {
                                                                    phi_10766_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                }
                                                                let _e5119_ = phi_10766_;
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_10777_ = _e4038_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_10777_ = _e4038_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_10777_ = _e4038_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_10777_ = _e4038_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5126_ = phi_10777_;
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_10788_ = _e4036_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_10788_ = _e4036_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_10788_ = _e4036_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_10788_ = _e4036_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5133_ = phi_10788_;
                                                                if _e4452_ {
                                                                } else {
                                                                    let _e5135_ = (_e4450_ & 127u);
                                                                    if (_e5135_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5135_] = _e5119_.member;
                                                                    let _e5140_ = (128u + _e5135_);
                                                                    if (_e5140_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5140_] = _e5119_.member_1_;
                                                                    let _e5144_ = (256u + _e5135_);
                                                                    if (_e5144_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5144_] = _e5119_.member_2_;
                                                                    let _e5148_ = (384u + _e5135_);
                                                                    if (_e5148_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5148_] = _e5119_.member_3_;
                                                                    let _e5152_ = (512u + _e5135_);
                                                                    if (_e5152_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5152_] = _e5119_.member_4_;
                                                                    let _e5156_ = (640u + _e5135_);
                                                                    if (_e5156_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5156_] = _e5119_.member_5_;
                                                                }
                                                                workgroupBarrier();
                                                                if _e4452_ {
                                                                    let _e5159_ = (_e4450_ & 127u);
                                                                    if (_e5159_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5162_ = scan_scratch[_e5159_];
                                                                    let _e5163_ = (128u + _e5159_);
                                                                    if (_e5163_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5166_ = scan_scratch[_e5163_];
                                                                    let _e5167_ = (256u + _e5159_);
                                                                    if (_e5167_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5170_ = scan_scratch[_e5167_];
                                                                    let _e5171_ = (384u + _e5159_);
                                                                    if (_e5171_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5174_ = scan_scratch[_e5171_];
                                                                    let _e5175_ = (512u + _e5159_);
                                                                    if (_e5175_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5178_ = scan_scratch[_e5175_];
                                                                    let _e5179_ = (640u + _e5159_);
                                                                    if (_e5179_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5182_ = scan_scratch[_e5179_];
                                                                    phi_10934_ = type_23_(((_e5119_.member * _e5162_) + (_e5119_.member_1_ * _e5170_)), ((_e5119_.member * _e5166_) + (_e5119_.member_1_ * _e5174_)), ((_e5119_.member_2_ * _e5162_) + (_e5119_.member_3_ * _e5170_)), ((_e5119_.member_2_ * _e5166_) + (_e5119_.member_3_ * _e5174_)), (((_e5119_.member * _e5178_) + (_e5119_.member_1_ * _e5182_)) + _e5119_.member_4_), (((_e5119_.member_2_ * _e5178_) + (_e5119_.member_3_ * _e5182_)) + _e5119_.member_5_));
                                                                    phi_10935_ = type_23_(_e5162_, _e5166_, _e5170_, _e5174_, _e5178_, _e5182_);
                                                                } else {
                                                                    phi_10934_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                    phi_10935_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                }
                                                                let _e5212_ = phi_10934_;
                                                                let _e5214_ = phi_10935_;
                                                                workgroupBarrier();
                                                                if _e4452_ {
                                                                    let _e5215_ = (_e4450_ & 127u);
                                                                    if (_e5215_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5215_] = _e5212_.member;
                                                                    let _e5220_ = (128u + _e5215_);
                                                                    if (_e5220_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5220_] = _e5212_.member_1_;
                                                                    let _e5224_ = (256u + _e5215_);
                                                                    if (_e5224_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5224_] = _e5212_.member_2_;
                                                                    let _e5228_ = (384u + _e5215_);
                                                                    if (_e5228_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5228_] = _e5212_.member_3_;
                                                                    let _e5232_ = (512u + _e5215_);
                                                                    if (_e5232_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5232_] = _e5212_.member_4_;
                                                                    let _e5236_ = (640u + _e5215_);
                                                                    if (_e5236_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5236_] = _e5212_.member_5_;
                                                                }
                                                                workgroupBarrier();
                                                                if _e4557_ {
                                                                    let _e5239_ = (_e4448_ & 127u);
                                                                    if (_e5239_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5242_ = scan_scratch[_e5239_];
                                                                    let _e5243_ = (128u + _e5239_);
                                                                    if (_e5243_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5246_ = scan_scratch[_e5243_];
                                                                    let _e5247_ = (256u + _e5239_);
                                                                    if (_e5247_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5250_ = scan_scratch[_e5247_];
                                                                    let _e5251_ = (384u + _e5239_);
                                                                    if (_e5251_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5254_ = scan_scratch[_e5251_];
                                                                    let _e5255_ = (512u + _e5239_);
                                                                    if (_e5255_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5258_ = scan_scratch[_e5255_];
                                                                    let _e5259_ = (640u + _e5239_);
                                                                    if (_e5259_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5262_ = scan_scratch[_e5259_];
                                                                    phi_11041_ = type_23_(_e5242_, _e5246_, _e5250_, _e5254_, _e5258_, _e5262_);
                                                                } else {
                                                                    phi_11041_ = type_23_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                }
                                                                let _e5265_ = phi_11041_;
                                                                phi_11043_ = 1u;
                                                                phi_11046_ = _e5265_;
                                                                loop {
                                                                    let _e5267_ = phi_11043_;
                                                                    let _e5269_ = phi_11046_;
                                                                    let _e5270_ = (_e5267_ < 128u);
                                                                    if _e5270_ {
                                                                        if _e4557_ {
                                                                            let _e5271_ = (_e4448_ >= _e5267_);
                                                                            if _e5271_ {
                                                                                let _e5273_ = ((_e4448_ - _e5267_) & 127u);
                                                                                if (_e5273_ < 1024u) {
                                                                                } else {
                                                                                    phi_15083_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5276_ = scan_scratch[_e5273_];
                                                                                let _e5277_ = (128u + _e5273_);
                                                                                if (_e5277_ < 1024u) {
                                                                                } else {
                                                                                    phi_15083_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5280_ = scan_scratch[_e5277_];
                                                                                let _e5281_ = (256u + _e5273_);
                                                                                if (_e5281_ < 1024u) {
                                                                                } else {
                                                                                    phi_15083_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5284_ = scan_scratch[_e5281_];
                                                                                let _e5285_ = (384u + _e5273_);
                                                                                if (_e5285_ < 1024u) {
                                                                                } else {
                                                                                    phi_15083_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5288_ = scan_scratch[_e5285_];
                                                                                let _e5289_ = (512u + _e5273_);
                                                                                if (_e5289_ < 1024u) {
                                                                                } else {
                                                                                    phi_15083_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5292_ = scan_scratch[_e5289_];
                                                                                let _e5293_ = (640u + _e5273_);
                                                                                if (_e5293_ < 1024u) {
                                                                                } else {
                                                                                    phi_15083_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5296_ = scan_scratch[_e5293_];
                                                                                phi_11146_ = type_23_(((_e5269_.member * _e5276_) + (_e5269_.member_1_ * _e5284_)), ((_e5269_.member * _e5280_) + (_e5269_.member_1_ * _e5288_)), ((_e5269_.member_2_ * _e5276_) + (_e5269_.member_3_ * _e5284_)), ((_e5269_.member_2_ * _e5280_) + (_e5269_.member_3_ * _e5288_)), (((_e5269_.member * _e5292_) + (_e5269_.member_1_ * _e5296_)) + _e5269_.member_4_), (((_e5269_.member_2_ * _e5292_) + (_e5269_.member_3_ * _e5296_)) + _e5269_.member_5_));
                                                                            } else {
                                                                                phi_11146_ = type_23_();
                                                                            }
                                                                            let _e5325_ = phi_11146_;
                                                                            phi_11148_ = _e5325_;
                                                                            phi_11149_ = select(true, false, _e5271_);
                                                                        } else {
                                                                            phi_11148_ = type_23_();
                                                                            phi_11149_ = true;
                                                                        }
                                                                        let _e5328_ = phi_11148_;
                                                                        let _e5330_ = phi_11149_;
                                                                        if _e5330_ {
                                                                            phi_11153_ = _e5269_;
                                                                        } else {
                                                                            phi_11153_ = _e5328_;
                                                                        }
                                                                        let _e5332_ = phi_11153_;
                                                                        workgroupBarrier();
                                                                        if _e4557_ {
                                                                            let _e5333_ = (_e4448_ & 127u);
                                                                            if (_e5333_ < 1024u) {
                                                                            } else {
                                                                                phi_15083_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e5333_] = _e5332_.member;
                                                                            let _e5338_ = (128u + _e5333_);
                                                                            if (_e5338_ < 1024u) {
                                                                            } else {
                                                                                phi_15083_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e5338_] = _e5332_.member_1_;
                                                                            let _e5342_ = (256u + _e5333_);
                                                                            if (_e5342_ < 1024u) {
                                                                            } else {
                                                                                phi_15083_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e5342_] = _e5332_.member_2_;
                                                                            let _e5346_ = (384u + _e5333_);
                                                                            if (_e5346_ < 1024u) {
                                                                            } else {
                                                                                phi_15083_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e5346_] = _e5332_.member_3_;
                                                                            let _e5350_ = (512u + _e5333_);
                                                                            if (_e5350_ < 1024u) {
                                                                            } else {
                                                                                phi_15083_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e5350_] = _e5332_.member_4_;
                                                                            let _e5354_ = (640u + _e5333_);
                                                                            if (_e5354_ < 1024u) {
                                                                            } else {
                                                                                phi_15083_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e5354_] = _e5332_.member_5_;
                                                                            phi_11206_ = _e5332_;
                                                                        } else {
                                                                            phi_11206_ = _e5269_;
                                                                        }
                                                                        let _e5358_ = phi_11206_;
                                                                        workgroupBarrier();
                                                                        phi_11044_ = (_e5267_ << bitcast<u32>(1i));
                                                                        phi_11047_ = _e5358_;
                                                                    } else {
                                                                        phi_11044_ = u32();
                                                                        phi_11047_ = type_23_();
                                                                    }
                                                                    let _e5362_ = phi_11044_;
                                                                    let _e5364_ = phi_11047_;
                                                                    phi_11043_ = _e5362_;
                                                                    phi_11046_ = _e5364_;
                                                                    phi_15083_ = _e4686_;
                                                                    if !(_e5270_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5367_ = phi_15083_;
                                                                phi_15243_ = _e5367_;
                                                                if _e5367_ {
                                                                    break;
                                                                }
                                                                if _e4687_ {
                                                                    phi_11270_ = array<f32, 2>(_e5126_, _e5133_);
                                                                } else {
                                                                    let _e5369_ = ((_e4450_ - 1u) & 127u);
                                                                    if (_e5369_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5372_ = scan_scratch[_e5369_];
                                                                    let _e5373_ = (128u + _e5369_);
                                                                    if (_e5373_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5376_ = scan_scratch[_e5373_];
                                                                    let _e5377_ = (256u + _e5369_);
                                                                    if (_e5377_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5380_ = scan_scratch[_e5377_];
                                                                    let _e5381_ = (384u + _e5369_);
                                                                    if (_e5381_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5384_ = scan_scratch[_e5381_];
                                                                    let _e5385_ = (512u + _e5369_);
                                                                    if (_e5385_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5388_ = scan_scratch[_e5385_];
                                                                    let _e5389_ = (640u + _e5369_);
                                                                    if (_e5389_ < 1024u) {
                                                                    } else {
                                                                        phi_15243_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5392_ = scan_scratch[_e5389_];
                                                                    phi_11270_ = array<f32, 2>((((_e5372_ * _e5126_) + (_e5376_ * _e5133_)) + _e5388_), (((_e5380_ * _e5126_) + (_e5384_ * _e5133_)) + _e5392_));
                                                                }
                                                                let _e5403_ = phi_11270_;
                                                                if _e4452_ {
                                                                    phi_11293_ = array<f32, 2>((((_e5214_.member * _e5403_[0]) + (_e5214_.member_1_ * _e5403_[1])) + _e5214_.member_4_), (((_e5214_.member_2_ * _e5403_[0]) + (_e5214_.member_3_ * _e5403_[1])) + _e5214_.member_5_));
                                                                } else {
                                                                    phi_11293_ = _e5403_;
                                                                }
                                                                let _e5422_ = phi_11293_;
                                                                workgroupBarrier();
                                                                if _e4743_ {
                                                                    phi_11352_ = 0u;
                                                                } else {
                                                                    if (_e3366_ <= 256u) {
                                                                        phi_11351_ = (_e3366_ - 1u);
                                                                    } else {
                                                                        phi_11351_ = 255u;
                                                                    }
                                                                    let _e5426_ = phi_11351_;
                                                                    phi_11352_ = _e5426_;
                                                                }
                                                                let _e5428_ = phi_11352_;
                                                                if _e4743_ {
                                                                    if (_e4448_ == 0u) {
                                                                        scan_scratch[0] = _e5126_;
                                                                        scan_scratch[1] = _e5133_;
                                                                    }
                                                                } else {
                                                                    if (_e4448_ == _e5428_) {
                                                                        let _e5446_ = bitcast<u32>((((_e5119_.member * _e5422_[0]) + (_e5119_.member_1_ * _e5422_[1])) + _e5119_.member_4_));
                                                                        let _e5447_ = (_e5446_ & 2139095040u);
                                                                        if (_e5447_ == 2139095040u) {
                                                                            phi_11395_ = true;
                                                                        } else {
                                                                            phi_11395_ = (_e5447_ == 0u);
                                                                        }
                                                                        let _e5451_ = phi_11395_;
                                                                        scan_scratch[0] = bitcast<f32>(select(_e5446_, 0u, _e5451_));
                                                                        let _e5454_ = bitcast<u32>((((_e5119_.member_2_ * _e5422_[0]) + (_e5119_.member_3_ * _e5422_[1])) + _e5119_.member_5_));
                                                                        let _e5455_ = (_e5454_ & 2139095040u);
                                                                        if (_e5455_ == 2139095040u) {
                                                                            phi_11412_ = true;
                                                                        } else {
                                                                            phi_11412_ = (_e5455_ == 0u);
                                                                        }
                                                                        let _e5459_ = phi_11412_;
                                                                        scan_scratch[1] = bitcast<f32>(select(_e5454_, 0u, _e5459_));
                                                                    }
                                                                }
                                                                workgroupBarrier();
                                                                let _e5463_ = scan_scratch[0];
                                                                let _e5464_ = scan_scratch[1];
                                                                workgroupBarrier();
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_11433_ = vec4<f32>(_e5463_, _e4038_.y, _e4038_.z, _e4038_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_11433_ = vec4<f32>(_e4038_.x, _e5463_, _e4038_.z, _e4038_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_11433_ = vec4<f32>(_e4038_.x, _e4038_.y, _e5463_, _e4038_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_11433_ = vec4<f32>(_e4038_.x, _e4038_.y, _e4038_.z, _e5463_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5487_ = phi_11433_;
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_11444_ = vec4<f32>(_e5464_, _e4036_.y, _e4036_.z, _e4036_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_11444_ = vec4<f32>(_e4036_.x, _e5464_, _e4036_.z, _e4036_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_11444_ = vec4<f32>(_e4036_.x, _e4036_.y, _e5464_, _e4036_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_11444_ = vec4<f32>(_e4036_.x, _e4036_.y, _e4036_.z, _e5464_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5510_ = phi_11444_;
                                                                if _e3360_ {
                                                                    let _e5512_ = (_e4251_ - _e5422_[1]);
                                                                    let _e5516_ = ((_e5106_ * _e5422_[0]) + (_e5107_ * _e5512_));
                                                                    let _e5520_ = ((_e5422_[1] + (_e5107_ * _e5422_[0])) + (_e5108_ * _e5512_));
                                                                    let _e5524_ = bitcast<u32>(_e5520_);
                                                                    let _e5525_ = (_e5524_ & 2139095040u);
                                                                    if (_e5525_ == 2139095040u) {
                                                                        phi_11473_ = true;
                                                                    } else {
                                                                        phi_11473_ = (_e5525_ == 0u);
                                                                    }
                                                                    let _e5529_ = phi_11473_;
                                                                    let _e5531_ = bitcast<f32>(select(_e5524_, 0u, _e5529_));
                                                                    switch bitcast<i32>(_e4058_) {
                                                                        case 0: {
                                                                            phi_11489_ = vec4<f32>(_e5531_, _e4048_.y, _e4048_.z, _e4048_.w);
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_11489_ = vec4<f32>(_e4048_.x, _e5531_, _e4048_.z, _e4048_.w);
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_11489_ = vec4<f32>(_e4048_.x, _e4048_.y, _e5531_, _e4048_.w);
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_11489_ = vec4<f32>(_e4048_.x, _e4048_.y, _e4048_.z, _e5531_);
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e5554_ = phi_11489_;
                                                                    let _e5555_ = bitcast<u32>(_e5516_);
                                                                    let _e5556_ = (_e5555_ & 2139095040u);
                                                                    if (_e5556_ == 2139095040u) {
                                                                        phi_11500_ = true;
                                                                    } else {
                                                                        phi_11500_ = (_e5556_ == 0u);
                                                                    }
                                                                    let _e5560_ = phi_11500_;
                                                                    let _e5562_ = bitcast<f32>(select(_e5555_, 0u, _e5560_));
                                                                    switch bitcast<i32>(_e4058_) {
                                                                        case 0: {
                                                                            phi_11516_ = vec4<f32>(_e5562_, _e4046_.y, _e4046_.z, _e4046_.w);
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_11516_ = vec4<f32>(_e4046_.x, _e5562_, _e4046_.z, _e4046_.w);
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_11516_ = vec4<f32>(_e4046_.x, _e4046_.y, _e5562_, _e4046_.w);
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_11516_ = vec4<f32>(_e4046_.x, _e4046_.y, _e4046_.z, _e5562_);
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e5585_ = phi_11516_;
                                                                    let _e5586_ = bitcast<u32>(((_e4251_ - (_e5092_ * _e5516_)) - _e5520_));
                                                                    let _e5587_ = (_e5586_ & 2139095040u);
                                                                    if (_e5587_ == 2139095040u) {
                                                                        phi_11527_ = true;
                                                                    } else {
                                                                        phi_11527_ = (_e5587_ == 0u);
                                                                    }
                                                                    let _e5591_ = phi_11527_;
                                                                    let _e5593_ = bitcast<f32>(select(_e5586_, 0u, _e5591_));
                                                                    switch bitcast<i32>(_e4058_) {
                                                                        case 0: {
                                                                            phi_11543_ = vec4<f32>(_e5593_, _e4044_.y, _e4044_.z, _e4044_.w);
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_11543_ = vec4<f32>(_e4044_.x, _e5593_, _e4044_.z, _e4044_.w);
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_11543_ = vec4<f32>(_e4044_.x, _e4044_.y, _e5593_, _e4044_.w);
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_11543_ = vec4<f32>(_e4044_.x, _e4044_.y, _e4044_.z, _e5593_);
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e5616_ = phi_11543_;
                                                                    phi_11544_ = _e5616_;
                                                                    phi_11545_ = _e5585_;
                                                                    phi_11546_ = _e5554_;
                                                                } else {
                                                                    phi_11544_ = _e4044_;
                                                                    phi_11545_ = _e4046_;
                                                                    phi_11546_ = _e4048_;
                                                                }
                                                                let _e5618_ = phi_11544_;
                                                                let _e5620_ = phi_11545_;
                                                                let _e5622_ = phi_11546_;
                                                                phi_15209_ = _e5367_;
                                                                phi_11547_ = _e5510_;
                                                                phi_11548_ = _e5487_;
                                                                phi_11549_ = _e5618_;
                                                                phi_11550_ = _e5620_;
                                                                phi_11551_ = _e5622_;
                                                            }
                                                            let _e5624_ = phi_15209_;
                                                            let _e5626_ = phi_11547_;
                                                            let _e5628_ = phi_11548_;
                                                            let _e5630_ = phi_11549_;
                                                            let _e5632_ = phi_11550_;
                                                            let _e5634_ = phi_11551_;
                                                            phi_15208_ = _e5624_;
                                                            phi_11552_ = _e5626_;
                                                            phi_11553_ = _e5628_;
                                                            phi_11554_ = _e4837_;
                                                            phi_11555_ = _e4814_;
                                                            phi_11556_ = _e5630_;
                                                            phi_11557_ = _e5632_;
                                                            phi_11558_ = _e5634_;
                                                            phi_11559_ = _e4945_;
                                                            phi_11560_ = _e4947_;
                                                            phi_11561_ = _e4949_;
                                                        }
                                                        let _e5636_ = phi_15208_;
                                                        let _e5638_ = phi_11552_;
                                                        let _e5640_ = phi_11553_;
                                                        let _e5642_ = phi_11554_;
                                                        let _e5644_ = phi_11555_;
                                                        let _e5646_ = phi_11556_;
                                                        let _e5648_ = phi_11557_;
                                                        let _e5650_ = phi_11558_;
                                                        let _e5652_ = phi_11559_;
                                                        let _e5654_ = phi_11560_;
                                                        let _e5656_ = phi_11561_;
                                                        phi_15207_ = _e5636_;
                                                        phi_11562_ = _e5638_;
                                                        phi_11563_ = _e5640_;
                                                        phi_11564_ = _e5642_;
                                                        phi_11565_ = _e5644_;
                                                        phi_11566_ = _e5646_;
                                                        phi_11567_ = _e5648_;
                                                        phi_11568_ = _e5650_;
                                                        phi_11569_ = _e5652_;
                                                        phi_11570_ = _e5654_;
                                                        phi_11571_ = _e5656_;
                                                        phi_11572_ = _e4262_;
                                                    } else {
                                                        phi_15207_ = _e4034_;
                                                        phi_11562_ = vec4<f32>();
                                                        phi_11563_ = vec4<f32>();
                                                        phi_11564_ = vec4<f32>();
                                                        phi_11565_ = vec4<f32>();
                                                        phi_11566_ = vec4<f32>();
                                                        phi_11567_ = vec4<f32>();
                                                        phi_11568_ = vec4<f32>();
                                                        phi_11569_ = vec4<f32>();
                                                        phi_11570_ = vec4<f32>();
                                                        phi_11571_ = vec4<f32>();
                                                        phi_11572_ = true;
                                                    }
                                                    let _e5658_ = phi_15207_;
                                                    let _e5660_ = phi_11562_;
                                                    let _e5662_ = phi_11563_;
                                                    let _e5664_ = phi_11564_;
                                                    let _e5666_ = phi_11565_;
                                                    let _e5668_ = phi_11566_;
                                                    let _e5670_ = phi_11567_;
                                                    let _e5672_ = phi_11568_;
                                                    let _e5674_ = phi_11569_;
                                                    let _e5676_ = phi_11570_;
                                                    let _e5678_ = phi_11571_;
                                                    let _e5680_ = phi_11572_;
                                                    if _e5680_ {
                                                        let _e5683_ = (1f + (_e4089_ * (_e4089_ + _e4120_)));
                                                        let _e5686_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5683_)));
                                                        let _e5690_ = (_e5686_ + (_e5686_ * (1f - (_e5683_ * _e5686_))));
                                                        let _e5694_ = (_e5690_ + (_e5690_ * (1f - (_e5683_ * _e5690_))));
                                                        let _e5695_ = (_e4089_ * _e5694_);
                                                        let _e5696_ = (_e4089_ * _e5695_);
                                                        if _e136_ {
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_11605_ = _e4042_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_11605_ = _e4042_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_11605_ = _e4042_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_11605_ = _e4042_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e6291_ = phi_11605_;
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_11616_ = _e4040_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_11616_ = _e4040_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_11616_ = _e4040_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_11616_ = _e4040_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e6298_ = phi_11616_;
                                                            let _e6299_ = array<f32, 2>(_e6291_, _e6298_);
                                                            let _e6300_ = (_e111_ & 255u);
                                                            let _e6301_ = (_e5695_ + _e5695_);
                                                            let _e6302_ = (_e5696_ + _e5696_);
                                                            let _e6304_ = ((_e5694_ + _e5694_) - 1f);
                                                            let _e6305_ = -(_e6301_);
                                                            let _e6306_ = (1f - _e6302_);
                                                            if _e3360_ {
                                                                phi_11629_ = (_e6301_ * _e4230_);
                                                            } else {
                                                                phi_11629_ = 0f;
                                                            }
                                                            let _e6309_ = phi_11629_;
                                                            if _e3360_ {
                                                                phi_11634_ = (_e6302_ * _e4230_);
                                                            } else {
                                                                phi_11634_ = 0f;
                                                            }
                                                            let _e6312_ = phi_11634_;
                                                            let _e6313_ = (_e6300_ == 0u);
                                                            if _e6313_ {
                                                                if (_e3366_ > 0u) {
                                                                    phi_11651_ = (_e6312_ + ((_e6301_ * _e6291_) + (_e6306_ * _e6298_)));
                                                                    phi_11652_ = (_e6309_ + ((_e6304_ * _e6291_) + (_e6305_ * _e6298_)));
                                                                } else {
                                                                    phi_11651_ = _e6312_;
                                                                    phi_11652_ = _e6309_;
                                                                }
                                                                let _e6324_ = phi_11651_;
                                                                let _e6326_ = phi_11652_;
                                                                phi_11653_ = _e6324_;
                                                                phi_11654_ = _e6326_;
                                                            } else {
                                                                phi_11653_ = _e6312_;
                                                                phi_11654_ = _e6309_;
                                                            }
                                                            let _e6328_ = phi_11653_;
                                                            let _e6330_ = phi_11654_;
                                                            let _e6331_ = (_e6300_ < 1024u);
                                                            if _e6331_ {
                                                            } else {
                                                                phi_15243_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e6300_] = _e6330_;
                                                            let _e6333_ = (256u + _e6300_);
                                                            let _e6334_ = (_e6333_ < 1024u);
                                                            if _e6334_ {
                                                            } else {
                                                                phi_15243_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e6333_] = _e6328_;
                                                            workgroupBarrier();
                                                            phi_11669_ = _e6306_;
                                                            phi_11672_ = _e6301_;
                                                            phi_11674_ = _e6305_;
                                                            phi_11676_ = _e6304_;
                                                            phi_11678_ = 1u;
                                                            phi_11680_ = _e6328_;
                                                            phi_11682_ = _e6330_;
                                                            loop {
                                                                let _e6337_ = phi_11669_;
                                                                let _e6339_ = phi_11672_;
                                                                let _e6341_ = phi_11674_;
                                                                let _e6343_ = phi_11676_;
                                                                let _e6345_ = phi_11678_;
                                                                let _e6347_ = phi_11680_;
                                                                let _e6349_ = phi_11682_;
                                                                let _e6350_ = (_e6345_ < 256u);
                                                                if _e6350_ {
                                                                    if (_e6300_ >= _e6345_) {
                                                                        let _e6353_ = ((_e6300_ - _e6345_) & 255u);
                                                                        if (_e6353_ < 1024u) {
                                                                        } else {
                                                                            phi_15233_ = true;
                                                                            break;
                                                                        }
                                                                        let _e6356_ = scan_scratch[_e6353_];
                                                                        let _e6357_ = (256u + _e6353_);
                                                                        if (_e6357_ < 1024u) {
                                                                        } else {
                                                                            phi_15233_ = true;
                                                                            break;
                                                                        }
                                                                        let _e6360_ = scan_scratch[_e6357_];
                                                                        phi_11719_ = (((_e6339_ * _e6356_) + (_e6337_ * _e6360_)) + _e6347_);
                                                                        phi_11720_ = (((_e6343_ * _e6356_) + (_e6341_ * _e6360_)) + _e6349_);
                                                                    } else {
                                                                        phi_11719_ = _e6347_;
                                                                        phi_11720_ = _e6349_;
                                                                    }
                                                                    let _e6370_ = phi_11719_;
                                                                    let _e6372_ = phi_11720_;
                                                                    workgroupBarrier();
                                                                    if _e6331_ {
                                                                    } else {
                                                                        phi_15233_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e6300_] = _e6372_;
                                                                    if _e6334_ {
                                                                    } else {
                                                                        phi_15233_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e6333_] = _e6370_;
                                                                    let _e6376_ = (_e6343_ + _e6337_);
                                                                    workgroupBarrier();
                                                                    phi_11670_ = ((_e6339_ * _e6341_) + (_e6337_ * _e6337_));
                                                                    phi_11673_ = (_e6339_ * _e6376_);
                                                                    phi_11675_ = (_e6341_ * _e6376_);
                                                                    phi_11677_ = ((_e6343_ * _e6343_) + (_e6341_ * _e6339_));
                                                                    phi_11679_ = (_e6345_ << bitcast<u32>(1i));
                                                                    phi_11681_ = _e6370_;
                                                                    phi_11683_ = _e6372_;
                                                                } else {
                                                                    phi_11670_ = f32();
                                                                    phi_11673_ = f32();
                                                                    phi_11675_ = f32();
                                                                    phi_11677_ = f32();
                                                                    phi_11679_ = u32();
                                                                    phi_11681_ = f32();
                                                                    phi_11683_ = f32();
                                                                }
                                                                let _e6385_ = phi_11670_;
                                                                let _e6387_ = phi_11673_;
                                                                let _e6389_ = phi_11675_;
                                                                let _e6391_ = phi_11677_;
                                                                let _e6393_ = phi_11679_;
                                                                let _e6395_ = phi_11681_;
                                                                let _e6397_ = phi_11683_;
                                                                phi_11669_ = _e6385_;
                                                                phi_11672_ = _e6387_;
                                                                phi_11674_ = _e6389_;
                                                                phi_11676_ = _e6391_;
                                                                phi_11678_ = _e6393_;
                                                                phi_11680_ = _e6395_;
                                                                phi_11682_ = _e6397_;
                                                                phi_15233_ = _e5658_;
                                                                if !(_e6350_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e6400_ = phi_15233_;
                                                            phi_15243_ = _e6400_;
                                                            if _e6400_ {
                                                                break;
                                                            }
                                                            if _e6313_ {
                                                                phi_11769_ = _e6299_;
                                                            } else {
                                                                let _e6402_ = ((_e6300_ - 1u) & 255u);
                                                                if (_e6402_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e6405_ = scan_scratch[_e6402_];
                                                                let _e6406_ = (256u + _e6402_);
                                                                if (_e6406_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e6409_ = scan_scratch[_e6406_];
                                                                phi_11769_ = array<f32, 2>(_e6405_, _e6409_);
                                                            }
                                                            let _e6412_ = phi_11769_;
                                                            if (_e3366_ > 0u) {
                                                                if (_e3366_ <= 256u) {
                                                                    phi_11779_ = (_e3366_ - 1u);
                                                                } else {
                                                                    phi_11779_ = 255u;
                                                                }
                                                                let _e6417_ = phi_11779_;
                                                                if (_e6417_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e6420_ = scan_scratch[_e6417_];
                                                                let _e6421_ = bitcast<u32>(_e6420_);
                                                                let _e6422_ = (_e6421_ & 2139095040u);
                                                                if (_e6422_ == 2139095040u) {
                                                                    phi_11797_ = true;
                                                                } else {
                                                                    phi_11797_ = (_e6422_ == 0u);
                                                                }
                                                                let _e6426_ = phi_11797_;
                                                                let _e6429_ = (256u + _e6417_);
                                                                if (_e6429_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e6432_ = scan_scratch[_e6429_];
                                                                let _e6433_ = bitcast<u32>(_e6432_);
                                                                let _e6434_ = (_e6433_ & 2139095040u);
                                                                if (_e6434_ == 2139095040u) {
                                                                    phi_11821_ = true;
                                                                } else {
                                                                    phi_11821_ = (_e6434_ == 0u);
                                                                }
                                                                let _e6438_ = phi_11821_;
                                                                phi_11828_ = array<f32, 2>(bitcast<f32>(select(_e6421_, 0u, _e6426_)), bitcast<f32>(select(_e6433_, 0u, _e6438_)));
                                                            } else {
                                                                phi_11828_ = _e6299_;
                                                            }
                                                            let _e6443_ = phi_11828_;
                                                            workgroupBarrier();
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_11840_ = vec4<f32>(_e6443_[0], _e4042_.y, _e4042_.z, _e4042_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_11840_ = vec4<f32>(_e4042_.x, _e6443_[0], _e4042_.z, _e4042_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_11840_ = vec4<f32>(_e4042_.x, _e4042_.y, _e6443_[0], _e4042_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_11840_ = vec4<f32>(_e4042_.x, _e4042_.y, _e4042_.z, _e6443_[0]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e6467_ = phi_11840_;
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_11852_ = vec4<f32>(_e6443_[1], _e4040_.y, _e4040_.z, _e4040_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_11852_ = vec4<f32>(_e4040_.x, _e6443_[1], _e4040_.z, _e4040_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_11852_ = vec4<f32>(_e4040_.x, _e4040_.y, _e6443_[1], _e4040_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_11852_ = vec4<f32>(_e4040_.x, _e4040_.y, _e4040_.z, _e6443_[1]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e6491_ = phi_11852_;
                                                            if _e3360_ {
                                                                let _e6493_ = (_e4230_ - _e6412_[1]);
                                                                let _e6497_ = ((_e5694_ * _e6412_[0]) + (_e5695_ * _e6493_));
                                                                let _e6501_ = ((_e6412_[1] + (_e5695_ * _e6412_[0])) + (_e5696_ * _e6493_));
                                                                let _e6505_ = bitcast<u32>(_e6501_);
                                                                let _e6506_ = (_e6505_ & 2139095040u);
                                                                if (_e6506_ == 2139095040u) {
                                                                    phi_11881_ = true;
                                                                } else {
                                                                    phi_11881_ = (_e6506_ == 0u);
                                                                }
                                                                let _e6510_ = phi_11881_;
                                                                let _e6512_ = bitcast<f32>(select(_e6505_, 0u, _e6510_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_11897_ = vec4<f32>(_e6512_, _e4054_.y, _e4054_.z, _e4054_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_11897_ = vec4<f32>(_e4054_.x, _e6512_, _e4054_.z, _e4054_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_11897_ = vec4<f32>(_e4054_.x, _e4054_.y, _e6512_, _e4054_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_11897_ = vec4<f32>(_e4054_.x, _e4054_.y, _e4054_.z, _e6512_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e6535_ = phi_11897_;
                                                                let _e6536_ = bitcast<u32>(_e6497_);
                                                                let _e6537_ = (_e6536_ & 2139095040u);
                                                                if (_e6537_ == 2139095040u) {
                                                                    phi_11908_ = true;
                                                                } else {
                                                                    phi_11908_ = (_e6537_ == 0u);
                                                                }
                                                                let _e6541_ = phi_11908_;
                                                                let _e6543_ = bitcast<f32>(select(_e6536_, 0u, _e6541_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_11924_ = vec4<f32>(_e6543_, _e4052_.y, _e4052_.z, _e4052_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_11924_ = vec4<f32>(_e4052_.x, _e6543_, _e4052_.z, _e4052_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_11924_ = vec4<f32>(_e4052_.x, _e4052_.y, _e6543_, _e4052_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_11924_ = vec4<f32>(_e4052_.x, _e4052_.y, _e4052_.z, _e6543_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e6566_ = phi_11924_;
                                                                let _e6567_ = bitcast<u32>(((_e4230_ - (_e4120_ * _e6497_)) - _e6501_));
                                                                let _e6568_ = (_e6567_ & 2139095040u);
                                                                if (_e6568_ == 2139095040u) {
                                                                    phi_11935_ = true;
                                                                } else {
                                                                    phi_11935_ = (_e6568_ == 0u);
                                                                }
                                                                let _e6572_ = phi_11935_;
                                                                let _e6574_ = bitcast<f32>(select(_e6567_, 0u, _e6572_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_11951_ = vec4<f32>(_e6574_, _e4050_.y, _e4050_.z, _e4050_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_11951_ = vec4<f32>(_e4050_.x, _e6574_, _e4050_.z, _e4050_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_11951_ = vec4<f32>(_e4050_.x, _e4050_.y, _e6574_, _e4050_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_11951_ = vec4<f32>(_e4050_.x, _e4050_.y, _e4050_.z, _e6574_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e6597_ = phi_11951_;
                                                                phi_11952_ = _e6597_;
                                                                phi_11953_ = _e6566_;
                                                                phi_11954_ = _e6535_;
                                                            } else {
                                                                phi_11952_ = _e4050_;
                                                                phi_11953_ = _e4052_;
                                                                phi_11954_ = _e4054_;
                                                            }
                                                            let _e6599_ = phi_11952_;
                                                            let _e6601_ = phi_11953_;
                                                            let _e6603_ = phi_11954_;
                                                            phi_15246_ = _e6400_;
                                                            phi_12609_ = _e4036_;
                                                            phi_12610_ = _e4038_;
                                                            phi_12611_ = _e6491_;
                                                            phi_12612_ = _e6467_;
                                                            phi_12613_ = _e4044_;
                                                            phi_12614_ = _e4046_;
                                                            phi_12615_ = _e4048_;
                                                            phi_12616_ = _e6599_;
                                                            phi_12617_ = _e6601_;
                                                            phi_12618_ = _e6603_;
                                                        } else {
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_11965_ = _e4042_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_11965_ = _e4042_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_11965_ = _e4042_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_11965_ = _e4042_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e5703_ = phi_11965_;
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_11976_ = _e4040_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_11976_ = _e4040_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_11976_ = _e4040_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_11976_ = _e4040_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e5710_ = phi_11976_;
                                                            let _e5711_ = array<f32, 2>(_e5703_, _e5710_);
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_11988_ = _e4038_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_11988_ = _e4038_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_11988_ = _e4038_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_11988_ = _e4038_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e5718_ = phi_11988_;
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_11999_ = _e4036_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_11999_ = _e4036_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_11999_ = _e4036_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_11999_ = _e4036_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e5725_ = phi_11999_;
                                                            let _e5726_ = array<f32, 2>(_e5718_, _e5725_);
                                                            let _e5727_ = (_e111_ & 255u);
                                                            let _e5728_ = (_e5695_ + _e5695_);
                                                            let _e5729_ = (_e5696_ + _e5696_);
                                                            let _e5731_ = ((_e5694_ + _e5694_) - 1f);
                                                            let _e5732_ = -(_e5728_);
                                                            let _e5733_ = (1f - _e5729_);
                                                            if _e3360_ {
                                                                phi_12012_ = (_e5728_ * _e4230_);
                                                            } else {
                                                                phi_12012_ = 0f;
                                                            }
                                                            let _e5736_ = phi_12012_;
                                                            if _e3360_ {
                                                                phi_12017_ = (_e5729_ * _e4230_);
                                                            } else {
                                                                phi_12017_ = 0f;
                                                            }
                                                            let _e5739_ = phi_12017_;
                                                            if _e3360_ {
                                                                phi_12022_ = (_e5728_ * _e4251_);
                                                            } else {
                                                                phi_12022_ = 0f;
                                                            }
                                                            let _e5742_ = phi_12022_;
                                                            if _e3360_ {
                                                                phi_12027_ = (_e5729_ * _e4251_);
                                                            } else {
                                                                phi_12027_ = 0f;
                                                            }
                                                            let _e5745_ = phi_12027_;
                                                            let _e5746_ = (_e5727_ == 0u);
                                                            if _e5746_ {
                                                                if (_e3366_ > 0u) {
                                                                    phi_12052_ = (_e5745_ + ((_e5728_ * _e5718_) + (_e5733_ * _e5725_)));
                                                                    phi_12053_ = (_e5742_ + ((_e5731_ * _e5718_) + (_e5732_ * _e5725_)));
                                                                    phi_12054_ = (_e5739_ + ((_e5728_ * _e5703_) + (_e5733_ * _e5710_)));
                                                                    phi_12055_ = (_e5736_ + ((_e5731_ * _e5703_) + (_e5732_ * _e5710_)));
                                                                } else {
                                                                    phi_12052_ = _e5745_;
                                                                    phi_12053_ = _e5742_;
                                                                    phi_12054_ = _e5739_;
                                                                    phi_12055_ = _e5736_;
                                                                }
                                                                let _e5765_ = phi_12052_;
                                                                let _e5767_ = phi_12053_;
                                                                let _e5769_ = phi_12054_;
                                                                let _e5771_ = phi_12055_;
                                                                phi_12056_ = _e5765_;
                                                                phi_12057_ = _e5767_;
                                                                phi_12058_ = _e5769_;
                                                                phi_12059_ = _e5771_;
                                                            } else {
                                                                phi_12056_ = _e5745_;
                                                                phi_12057_ = _e5742_;
                                                                phi_12058_ = _e5739_;
                                                                phi_12059_ = _e5736_;
                                                            }
                                                            let _e5773_ = phi_12056_;
                                                            let _e5775_ = phi_12057_;
                                                            let _e5777_ = phi_12058_;
                                                            let _e5779_ = phi_12059_;
                                                            let _e5780_ = (_e5727_ < 1024u);
                                                            if _e5780_ {
                                                            } else {
                                                                phi_15243_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5727_] = _e5779_;
                                                            let _e5782_ = (256u + _e5727_);
                                                            let _e5783_ = (_e5782_ < 1024u);
                                                            if _e5783_ {
                                                            } else {
                                                                phi_15243_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5782_] = _e5777_;
                                                            let _e5785_ = (512u + _e5727_);
                                                            let _e5786_ = (_e5785_ < 1024u);
                                                            if _e5786_ {
                                                            } else {
                                                                phi_15243_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5785_] = _e5775_;
                                                            let _e5788_ = (768u + _e5727_);
                                                            let _e5789_ = (_e5788_ < 1024u);
                                                            if _e5789_ {
                                                            } else {
                                                                phi_15243_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5788_] = _e5773_;
                                                            workgroupBarrier();
                                                            phi_12088_ = _e5733_;
                                                            phi_12091_ = _e5728_;
                                                            phi_12093_ = _e5732_;
                                                            phi_12095_ = _e5731_;
                                                            phi_12097_ = 1u;
                                                            phi_12099_ = _e5773_;
                                                            phi_12101_ = _e5775_;
                                                            phi_12103_ = _e5777_;
                                                            phi_12105_ = _e5779_;
                                                            loop {
                                                                let _e5792_ = phi_12088_;
                                                                let _e5794_ = phi_12091_;
                                                                let _e5796_ = phi_12093_;
                                                                let _e5798_ = phi_12095_;
                                                                let _e5800_ = phi_12097_;
                                                                let _e5802_ = phi_12099_;
                                                                let _e5804_ = phi_12101_;
                                                                let _e5806_ = phi_12103_;
                                                                let _e5808_ = phi_12105_;
                                                                let _e5809_ = (_e5800_ < 256u);
                                                                if _e5809_ {
                                                                    if (_e5727_ >= _e5800_) {
                                                                        let _e5812_ = ((_e5727_ - _e5800_) & 255u);
                                                                        if (_e5812_ < 1024u) {
                                                                        } else {
                                                                            phi_15193_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5815_ = scan_scratch[_e5812_];
                                                                        let _e5816_ = (256u + _e5812_);
                                                                        if (_e5816_ < 1024u) {
                                                                        } else {
                                                                            phi_15193_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5819_ = scan_scratch[_e5816_];
                                                                        let _e5820_ = (512u + _e5812_);
                                                                        if (_e5820_ < 1024u) {
                                                                        } else {
                                                                            phi_15193_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5823_ = scan_scratch[_e5820_];
                                                                        let _e5824_ = (768u + _e5812_);
                                                                        if (_e5824_ < 1024u) {
                                                                        } else {
                                                                            phi_15193_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5827_ = scan_scratch[_e5824_];
                                                                        phi_12166_ = (((_e5794_ * _e5823_) + (_e5792_ * _e5827_)) + _e5802_);
                                                                        phi_12167_ = (((_e5798_ * _e5823_) + (_e5796_ * _e5827_)) + _e5804_);
                                                                        phi_12168_ = (((_e5794_ * _e5815_) + (_e5792_ * _e5819_)) + _e5806_);
                                                                        phi_12169_ = (((_e5798_ * _e5815_) + (_e5796_ * _e5819_)) + _e5808_);
                                                                    } else {
                                                                        phi_12166_ = _e5802_;
                                                                        phi_12167_ = _e5804_;
                                                                        phi_12168_ = _e5806_;
                                                                        phi_12169_ = _e5808_;
                                                                    }
                                                                    let _e5845_ = phi_12166_;
                                                                    let _e5847_ = phi_12167_;
                                                                    let _e5849_ = phi_12168_;
                                                                    let _e5851_ = phi_12169_;
                                                                    workgroupBarrier();
                                                                    if _e5780_ {
                                                                    } else {
                                                                        phi_15193_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5727_] = _e5851_;
                                                                    if _e5783_ {
                                                                    } else {
                                                                        phi_15193_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5782_] = _e5849_;
                                                                    if _e5786_ {
                                                                    } else {
                                                                        phi_15193_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5785_] = _e5847_;
                                                                    if _e5789_ {
                                                                    } else {
                                                                        phi_15193_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e5788_] = _e5845_;
                                                                    let _e5855_ = (_e5798_ + _e5792_);
                                                                    workgroupBarrier();
                                                                    phi_12089_ = ((_e5794_ * _e5796_) + (_e5792_ * _e5792_));
                                                                    phi_12092_ = (_e5794_ * _e5855_);
                                                                    phi_12094_ = (_e5796_ * _e5855_);
                                                                    phi_12096_ = ((_e5798_ * _e5798_) + (_e5796_ * _e5794_));
                                                                    phi_12098_ = (_e5800_ << bitcast<u32>(1i));
                                                                    phi_12100_ = _e5845_;
                                                                    phi_12102_ = _e5847_;
                                                                    phi_12104_ = _e5849_;
                                                                    phi_12106_ = _e5851_;
                                                                } else {
                                                                    phi_12089_ = f32();
                                                                    phi_12092_ = f32();
                                                                    phi_12094_ = f32();
                                                                    phi_12096_ = f32();
                                                                    phi_12098_ = u32();
                                                                    phi_12100_ = f32();
                                                                    phi_12102_ = f32();
                                                                    phi_12104_ = f32();
                                                                    phi_12106_ = f32();
                                                                }
                                                                let _e5864_ = phi_12089_;
                                                                let _e5866_ = phi_12092_;
                                                                let _e5868_ = phi_12094_;
                                                                let _e5870_ = phi_12096_;
                                                                let _e5872_ = phi_12098_;
                                                                let _e5874_ = phi_12100_;
                                                                let _e5876_ = phi_12102_;
                                                                let _e5878_ = phi_12104_;
                                                                let _e5880_ = phi_12106_;
                                                                phi_12088_ = _e5864_;
                                                                phi_12091_ = _e5866_;
                                                                phi_12093_ = _e5868_;
                                                                phi_12095_ = _e5870_;
                                                                phi_12097_ = _e5872_;
                                                                phi_12099_ = _e5874_;
                                                                phi_12101_ = _e5876_;
                                                                phi_12103_ = _e5878_;
                                                                phi_12105_ = _e5880_;
                                                                phi_15193_ = _e5658_;
                                                                if !(_e5809_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e5883_ = phi_15193_;
                                                            phi_15243_ = _e5883_;
                                                            if _e5883_ {
                                                                break;
                                                            }
                                                            if _e5746_ {
                                                                phi_12249_ = _e5726_;
                                                                phi_12250_ = _e5711_;
                                                            } else {
                                                                let _e5885_ = ((_e5727_ - 1u) & 255u);
                                                                if (_e5885_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e5888_ = scan_scratch[_e5885_];
                                                                let _e5889_ = (256u + _e5885_);
                                                                if (_e5889_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e5892_ = scan_scratch[_e5889_];
                                                                let _e5894_ = (512u + _e5885_);
                                                                if (_e5894_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e5897_ = scan_scratch[_e5894_];
                                                                let _e5898_ = (768u + _e5885_);
                                                                if (_e5898_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e5901_ = scan_scratch[_e5898_];
                                                                phi_12249_ = array<f32, 2>(_e5897_, _e5901_);
                                                                phi_12250_ = array<f32, 2>(_e5888_, _e5892_);
                                                            }
                                                            let _e5904_ = phi_12249_;
                                                            let _e5906_ = phi_12250_;
                                                            if (_e3366_ > 0u) {
                                                                if (_e3366_ <= 256u) {
                                                                    phi_12260_ = (_e3366_ - 1u);
                                                                } else {
                                                                    phi_12260_ = 255u;
                                                                }
                                                                let _e5911_ = phi_12260_;
                                                                if (_e5911_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e5914_ = scan_scratch[_e5911_];
                                                                let _e5915_ = bitcast<u32>(_e5914_);
                                                                let _e5916_ = (_e5915_ & 2139095040u);
                                                                if (_e5916_ == 2139095040u) {
                                                                    phi_12278_ = true;
                                                                } else {
                                                                    phi_12278_ = (_e5916_ == 0u);
                                                                }
                                                                let _e5920_ = phi_12278_;
                                                                let _e5923_ = (256u + _e5911_);
                                                                if (_e5923_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e5926_ = scan_scratch[_e5923_];
                                                                let _e5927_ = bitcast<u32>(_e5926_);
                                                                let _e5928_ = (_e5927_ & 2139095040u);
                                                                if (_e5928_ == 2139095040u) {
                                                                    phi_12302_ = true;
                                                                } else {
                                                                    phi_12302_ = (_e5928_ == 0u);
                                                                }
                                                                let _e5932_ = phi_12302_;
                                                                let _e5936_ = (512u + _e5911_);
                                                                if (_e5936_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e5939_ = scan_scratch[_e5936_];
                                                                let _e5940_ = bitcast<u32>(_e5939_);
                                                                let _e5941_ = (_e5940_ & 2139095040u);
                                                                if (_e5941_ == 2139095040u) {
                                                                    phi_12327_ = true;
                                                                } else {
                                                                    phi_12327_ = (_e5941_ == 0u);
                                                                }
                                                                let _e5945_ = phi_12327_;
                                                                let _e5948_ = (768u + _e5911_);
                                                                if (_e5948_ < 1024u) {
                                                                } else {
                                                                    phi_15243_ = true;
                                                                    break;
                                                                }
                                                                let _e5951_ = scan_scratch[_e5948_];
                                                                let _e5952_ = bitcast<u32>(_e5951_);
                                                                let _e5953_ = (_e5952_ & 2139095040u);
                                                                if (_e5953_ == 2139095040u) {
                                                                    phi_12351_ = true;
                                                                } else {
                                                                    phi_12351_ = (_e5953_ == 0u);
                                                                }
                                                                let _e5957_ = phi_12351_;
                                                                phi_12358_ = array<f32, 2>(bitcast<f32>(select(_e5940_, 0u, _e5945_)), bitcast<f32>(select(_e5952_, 0u, _e5957_)));
                                                                phi_12359_ = array<f32, 2>(bitcast<f32>(select(_e5915_, 0u, _e5920_)), bitcast<f32>(select(_e5927_, 0u, _e5932_)));
                                                            } else {
                                                                phi_12358_ = _e5726_;
                                                                phi_12359_ = _e5711_;
                                                            }
                                                            let _e5962_ = phi_12358_;
                                                            let _e5964_ = phi_12359_;
                                                            workgroupBarrier();
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_12371_ = vec4<f32>(_e5964_[0], _e4042_.y, _e4042_.z, _e4042_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_12371_ = vec4<f32>(_e4042_.x, _e5964_[0], _e4042_.z, _e4042_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_12371_ = vec4<f32>(_e4042_.x, _e4042_.y, _e5964_[0], _e4042_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_12371_ = vec4<f32>(_e4042_.x, _e4042_.y, _e4042_.z, _e5964_[0]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e5988_ = phi_12371_;
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_12383_ = vec4<f32>(_e5964_[1], _e4040_.y, _e4040_.z, _e4040_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_12383_ = vec4<f32>(_e4040_.x, _e5964_[1], _e4040_.z, _e4040_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_12383_ = vec4<f32>(_e4040_.x, _e4040_.y, _e5964_[1], _e4040_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_12383_ = vec4<f32>(_e4040_.x, _e4040_.y, _e4040_.z, _e5964_[1]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e6012_ = phi_12383_;
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_12395_ = vec4<f32>(_e5962_[0], _e4038_.y, _e4038_.z, _e4038_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_12395_ = vec4<f32>(_e4038_.x, _e5962_[0], _e4038_.z, _e4038_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_12395_ = vec4<f32>(_e4038_.x, _e4038_.y, _e5962_[0], _e4038_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_12395_ = vec4<f32>(_e4038_.x, _e4038_.y, _e4038_.z, _e5962_[0]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e6036_ = phi_12395_;
                                                            switch bitcast<i32>(_e4058_) {
                                                                case 0: {
                                                                    phi_12407_ = vec4<f32>(_e5962_[1], _e4036_.y, _e4036_.z, _e4036_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_12407_ = vec4<f32>(_e4036_.x, _e5962_[1], _e4036_.z, _e4036_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_12407_ = vec4<f32>(_e4036_.x, _e4036_.y, _e5962_[1], _e4036_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_12407_ = vec4<f32>(_e4036_.x, _e4036_.y, _e4036_.z, _e5962_[1]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e6060_ = phi_12407_;
                                                            if _e3360_ {
                                                                let _e6062_ = (_e4230_ - _e5906_[1]);
                                                                let _e6066_ = ((_e5694_ * _e5906_[0]) + (_e5695_ * _e6062_));
                                                                let _e6070_ = ((_e5906_[1] + (_e5695_ * _e5906_[0])) + (_e5696_ * _e6062_));
                                                                let _e6074_ = bitcast<u32>(_e6070_);
                                                                let _e6075_ = (_e6074_ & 2139095040u);
                                                                if (_e6075_ == 2139095040u) {
                                                                    phi_12436_ = true;
                                                                } else {
                                                                    phi_12436_ = (_e6075_ == 0u);
                                                                }
                                                                let _e6079_ = phi_12436_;
                                                                let _e6081_ = bitcast<f32>(select(_e6074_, 0u, _e6079_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_12452_ = vec4<f32>(_e6081_, _e4054_.y, _e4054_.z, _e4054_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_12452_ = vec4<f32>(_e4054_.x, _e6081_, _e4054_.z, _e4054_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_12452_ = vec4<f32>(_e4054_.x, _e4054_.y, _e6081_, _e4054_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_12452_ = vec4<f32>(_e4054_.x, _e4054_.y, _e4054_.z, _e6081_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e6104_ = phi_12452_;
                                                                let _e6105_ = bitcast<u32>(_e6066_);
                                                                let _e6106_ = (_e6105_ & 2139095040u);
                                                                if (_e6106_ == 2139095040u) {
                                                                    phi_12463_ = true;
                                                                } else {
                                                                    phi_12463_ = (_e6106_ == 0u);
                                                                }
                                                                let _e6110_ = phi_12463_;
                                                                let _e6112_ = bitcast<f32>(select(_e6105_, 0u, _e6110_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_12479_ = vec4<f32>(_e6112_, _e4052_.y, _e4052_.z, _e4052_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_12479_ = vec4<f32>(_e4052_.x, _e6112_, _e4052_.z, _e4052_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_12479_ = vec4<f32>(_e4052_.x, _e4052_.y, _e6112_, _e4052_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_12479_ = vec4<f32>(_e4052_.x, _e4052_.y, _e4052_.z, _e6112_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e6135_ = phi_12479_;
                                                                let _e6136_ = bitcast<u32>(((_e4230_ - (_e4120_ * _e6066_)) - _e6070_));
                                                                let _e6137_ = (_e6136_ & 2139095040u);
                                                                if (_e6137_ == 2139095040u) {
                                                                    phi_12490_ = true;
                                                                } else {
                                                                    phi_12490_ = (_e6137_ == 0u);
                                                                }
                                                                let _e6141_ = phi_12490_;
                                                                let _e6143_ = bitcast<f32>(select(_e6136_, 0u, _e6141_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_12506_ = vec4<f32>(_e6143_, _e4050_.y, _e4050_.z, _e4050_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_12506_ = vec4<f32>(_e4050_.x, _e6143_, _e4050_.z, _e4050_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_12506_ = vec4<f32>(_e4050_.x, _e4050_.y, _e6143_, _e4050_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_12506_ = vec4<f32>(_e4050_.x, _e4050_.y, _e4050_.z, _e6143_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e6166_ = phi_12506_;
                                                                let _e6168_ = (_e4251_ - _e5904_[1]);
                                                                let _e6172_ = ((_e5694_ * _e5904_[0]) + (_e5695_ * _e6168_));
                                                                let _e6176_ = ((_e5904_[1] + (_e5695_ * _e5904_[0])) + (_e5696_ * _e6168_));
                                                                let _e6180_ = bitcast<u32>(_e6176_);
                                                                let _e6181_ = (_e6180_ & 2139095040u);
                                                                if (_e6181_ == 2139095040u) {
                                                                    phi_12532_ = true;
                                                                } else {
                                                                    phi_12532_ = (_e6181_ == 0u);
                                                                }
                                                                let _e6185_ = phi_12532_;
                                                                let _e6187_ = bitcast<f32>(select(_e6180_, 0u, _e6185_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_12548_ = vec4<f32>(_e6187_, _e4048_.y, _e4048_.z, _e4048_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_12548_ = vec4<f32>(_e4048_.x, _e6187_, _e4048_.z, _e4048_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_12548_ = vec4<f32>(_e4048_.x, _e4048_.y, _e6187_, _e4048_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_12548_ = vec4<f32>(_e4048_.x, _e4048_.y, _e4048_.z, _e6187_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e6210_ = phi_12548_;
                                                                let _e6211_ = bitcast<u32>(_e6172_);
                                                                let _e6212_ = (_e6211_ & 2139095040u);
                                                                if (_e6212_ == 2139095040u) {
                                                                    phi_12559_ = true;
                                                                } else {
                                                                    phi_12559_ = (_e6212_ == 0u);
                                                                }
                                                                let _e6216_ = phi_12559_;
                                                                let _e6218_ = bitcast<f32>(select(_e6211_, 0u, _e6216_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_12575_ = vec4<f32>(_e6218_, _e4046_.y, _e4046_.z, _e4046_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_12575_ = vec4<f32>(_e4046_.x, _e6218_, _e4046_.z, _e4046_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_12575_ = vec4<f32>(_e4046_.x, _e4046_.y, _e6218_, _e4046_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_12575_ = vec4<f32>(_e4046_.x, _e4046_.y, _e4046_.z, _e6218_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e6241_ = phi_12575_;
                                                                let _e6242_ = bitcast<u32>(((_e4251_ - (_e4120_ * _e6172_)) - _e6176_));
                                                                let _e6243_ = (_e6242_ & 2139095040u);
                                                                if (_e6243_ == 2139095040u) {
                                                                    phi_12586_ = true;
                                                                } else {
                                                                    phi_12586_ = (_e6243_ == 0u);
                                                                }
                                                                let _e6247_ = phi_12586_;
                                                                let _e6249_ = bitcast<f32>(select(_e6242_, 0u, _e6247_));
                                                                switch bitcast<i32>(_e4058_) {
                                                                    case 0: {
                                                                        phi_12602_ = vec4<f32>(_e6249_, _e4044_.y, _e4044_.z, _e4044_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_12602_ = vec4<f32>(_e4044_.x, _e6249_, _e4044_.z, _e4044_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_12602_ = vec4<f32>(_e4044_.x, _e4044_.y, _e6249_, _e4044_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_12602_ = vec4<f32>(_e4044_.x, _e4044_.y, _e4044_.z, _e6249_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e6272_ = phi_12602_;
                                                                phi_12603_ = _e6272_;
                                                                phi_12604_ = _e6241_;
                                                                phi_12605_ = _e6210_;
                                                                phi_12606_ = _e6166_;
                                                                phi_12607_ = _e6135_;
                                                                phi_12608_ = _e6104_;
                                                            } else {
                                                                phi_12603_ = _e4044_;
                                                                phi_12604_ = _e4046_;
                                                                phi_12605_ = _e4048_;
                                                                phi_12606_ = _e4050_;
                                                                phi_12607_ = _e4052_;
                                                                phi_12608_ = _e4054_;
                                                            }
                                                            let _e6274_ = phi_12603_;
                                                            let _e6276_ = phi_12604_;
                                                            let _e6278_ = phi_12605_;
                                                            let _e6280_ = phi_12606_;
                                                            let _e6282_ = phi_12607_;
                                                            let _e6284_ = phi_12608_;
                                                            phi_15246_ = _e5883_;
                                                            phi_12609_ = _e6060_;
                                                            phi_12610_ = _e6036_;
                                                            phi_12611_ = _e6012_;
                                                            phi_12612_ = _e5988_;
                                                            phi_12613_ = _e6274_;
                                                            phi_12614_ = _e6276_;
                                                            phi_12615_ = _e6278_;
                                                            phi_12616_ = _e6280_;
                                                            phi_12617_ = _e6282_;
                                                            phi_12618_ = _e6284_;
                                                        }
                                                        let _e6605_ = phi_15246_;
                                                        let _e6607_ = phi_12609_;
                                                        let _e6609_ = phi_12610_;
                                                        let _e6611_ = phi_12611_;
                                                        let _e6613_ = phi_12612_;
                                                        let _e6615_ = phi_12613_;
                                                        let _e6617_ = phi_12614_;
                                                        let _e6619_ = phi_12615_;
                                                        let _e6621_ = phi_12616_;
                                                        let _e6623_ = phi_12617_;
                                                        let _e6625_ = phi_12618_;
                                                        phi_15245_ = _e6605_;
                                                        phi_12619_ = _e6607_;
                                                        phi_12620_ = _e6609_;
                                                        phi_12621_ = _e6611_;
                                                        phi_12622_ = _e6613_;
                                                        phi_12623_ = _e6615_;
                                                        phi_12624_ = _e6617_;
                                                        phi_12625_ = _e6619_;
                                                        phi_12626_ = _e6621_;
                                                        phi_12627_ = _e6623_;
                                                        phi_12628_ = _e6625_;
                                                    } else {
                                                        phi_15245_ = _e5658_;
                                                        phi_12619_ = _e5660_;
                                                        phi_12620_ = _e5662_;
                                                        phi_12621_ = _e5664_;
                                                        phi_12622_ = _e5666_;
                                                        phi_12623_ = _e5668_;
                                                        phi_12624_ = _e5670_;
                                                        phi_12625_ = _e5672_;
                                                        phi_12626_ = _e5674_;
                                                        phi_12627_ = _e5676_;
                                                        phi_12628_ = _e5678_;
                                                    }
                                                    let _e6627_ = phi_15245_;
                                                    let _e6629_ = phi_12619_;
                                                    let _e6631_ = phi_12620_;
                                                    let _e6633_ = phi_12621_;
                                                    let _e6635_ = phi_12622_;
                                                    let _e6637_ = phi_12623_;
                                                    let _e6639_ = phi_12624_;
                                                    let _e6641_ = phi_12625_;
                                                    let _e6643_ = phi_12626_;
                                                    let _e6645_ = phi_12627_;
                                                    let _e6647_ = phi_12628_;
                                                    phi_15244_ = _e6627_;
                                                    phi_7966_ = _e6629_;
                                                    phi_7969_ = _e6631_;
                                                    phi_7971_ = _e6633_;
                                                    phi_7973_ = _e6635_;
                                                    phi_7975_ = _e6637_;
                                                    phi_7977_ = _e6639_;
                                                    phi_7979_ = _e6641_;
                                                    phi_7981_ = _e6643_;
                                                    phi_7983_ = _e6645_;
                                                    phi_7985_ = _e6647_;
                                                    phi_7987_ = (_e4056_ + 1u);
                                                } else {
                                                    phi_15244_ = _e4034_;
                                                    phi_7966_ = vec4<f32>();
                                                    phi_7969_ = vec4<f32>();
                                                    phi_7971_ = vec4<f32>();
                                                    phi_7973_ = vec4<f32>();
                                                    phi_7975_ = vec4<f32>();
                                                    phi_7977_ = vec4<f32>();
                                                    phi_7979_ = vec4<f32>();
                                                    phi_7981_ = vec4<f32>();
                                                    phi_7983_ = vec4<f32>();
                                                    phi_7985_ = vec4<f32>();
                                                    phi_7987_ = u32();
                                                }
                                                let _e6650_ = phi_15244_;
                                                let _e6652_ = phi_7966_;
                                                let _e6654_ = phi_7969_;
                                                let _e6656_ = phi_7971_;
                                                let _e6658_ = phi_7973_;
                                                let _e6660_ = phi_7975_;
                                                let _e6662_ = phi_7977_;
                                                let _e6664_ = phi_7979_;
                                                let _e6666_ = phi_7981_;
                                                let _e6668_ = phi_7983_;
                                                let _e6670_ = phi_7985_;
                                                let _e6672_ = phi_7987_;
                                                phi_14829_ = _e6650_;
                                                phi_7965_ = _e6652_;
                                                phi_7968_ = _e6654_;
                                                phi_7970_ = _e6656_;
                                                phi_7972_ = _e6658_;
                                                phi_7974_ = _e6660_;
                                                phi_7976_ = _e6662_;
                                                phi_7978_ = _e6664_;
                                                phi_7980_ = _e6666_;
                                                phi_7982_ = _e6668_;
                                                phi_7984_ = _e6670_;
                                                phi_7986_ = _e6672_;
                                                phi_15243_ = _e6650_;
                                                if !(_e4057_) {
                                                    break;
                                                }
                                            }
                                            let _e6675_ = phi_15243_;
                                            phi_15300_ = _e6675_;
                                            if _e6675_ {
                                                break;
                                            }
                                            if _e3360_ {
                                                if (_e145_ == 2u) {
                                                    let _e7324_ = (_e3543_ * _e148_);
                                                    let _e7325_ = (_e7324_ < _e107_);
                                                    if _e7325_ {
                                                        if _e7325_ {
                                                        } else {
                                                            phi_15300_ = true;
                                                            break;
                                                        }
                                                        let _e7329_ = local_29_;
                                                        outputs.member[_e7324_] = _e7329_;
                                                    }
                                                    let _e7330_ = (_e7324_ + 1u);
                                                    let _e7331_ = (_e7330_ < _e107_);
                                                    if _e7331_ {
                                                        if _e7331_ {
                                                        } else {
                                                            phi_15300_ = true;
                                                            break;
                                                        }
                                                        let _e7335_ = local_30_;
                                                        outputs.member[_e7330_] = _e7335_;
                                                    }
                                                    let _e7336_ = (_e7324_ + 2u);
                                                    let _e7337_ = (_e7336_ < _e107_);
                                                    if _e7337_ {
                                                        if _e7337_ {
                                                        } else {
                                                            phi_15300_ = true;
                                                            break;
                                                        }
                                                        let _e7341_ = local_31_;
                                                        outputs.member[_e7336_] = _e7341_;
                                                    }
                                                    if _e136_ {
                                                    } else {
                                                        let _e7342_ = (_e7324_ + 3u);
                                                        let _e7343_ = (_e7342_ < _e107_);
                                                        if _e7343_ {
                                                            if _e7343_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e7347_ = local_32_;
                                                            outputs.member[_e7342_] = _e7347_;
                                                        }
                                                        let _e7348_ = (_e7324_ + 4u);
                                                        let _e7349_ = (_e7348_ < _e107_);
                                                        if _e7349_ {
                                                            if _e7349_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e7353_ = local_33_;
                                                            outputs.member[_e7348_] = _e7353_;
                                                        }
                                                        let _e7354_ = (_e7324_ + 5u);
                                                        let _e7355_ = (_e7354_ < _e107_);
                                                        if _e7355_ {
                                                            if _e7355_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e7359_ = local_34_;
                                                            outputs.member[_e7354_] = _e7359_;
                                                        }
                                                    }
                                                } else {
                                                    let _e6691_ = local_9_;
                                                    let _e6696_ = local_10_;
                                                    let _e6701_ = local_11_;
                                                    let _e6706_ = local_12_;
                                                    let _e6715_ = local_13_;
                                                    let _e6720_ = local_14_;
                                                    let _e6725_ = local_15_;
                                                    let _e6730_ = local_16_;
                                                    let _e6737_ = bitcast<u32>((((_e204_.x * _e3957_.member.x) + (_e190_.x * _e6691_.x)) + (_e197_.x * _e6715_.x)));
                                                    let _e6738_ = (_e6737_ & 2139095040u);
                                                    if (_e6738_ == 2139095040u) {
                                                        phi_12760_ = true;
                                                    } else {
                                                        phi_12760_ = (_e6738_ == 0u);
                                                    }
                                                    let _e6742_ = phi_12760_;
                                                    let _e6744_ = bitcast<f32>(select(_e6737_, 0u, _e6742_));
                                                    let _e6745_ = bitcast<u32>((((_e204_.y * _e3957_.member.y) + (_e190_.y * _e6696_.y)) + (_e197_.y * _e6720_.y)));
                                                    let _e6746_ = (_e6745_ & 2139095040u);
                                                    if (_e6746_ == 2139095040u) {
                                                        phi_12776_ = true;
                                                    } else {
                                                        phi_12776_ = (_e6746_ == 0u);
                                                    }
                                                    let _e6750_ = phi_12776_;
                                                    let _e6752_ = bitcast<f32>(select(_e6745_, 0u, _e6750_));
                                                    let _e6753_ = bitcast<u32>((((_e204_.z * _e3957_.member.z) + (_e190_.z * _e6701_.z)) + (_e197_.z * _e6725_.z)));
                                                    let _e6754_ = (_e6753_ & 2139095040u);
                                                    if (_e6754_ == 2139095040u) {
                                                        phi_12792_ = true;
                                                    } else {
                                                        phi_12792_ = (_e6754_ == 0u);
                                                    }
                                                    let _e6758_ = phi_12792_;
                                                    let _e6760_ = bitcast<f32>(select(_e6753_, 0u, _e6758_));
                                                    let _e6761_ = bitcast<u32>((((_e204_.w * _e3957_.member.w) + (_e190_.w * _e6706_.w)) + (_e197_.w * _e6730_.w)));
                                                    let _e6762_ = (_e6761_ & 2139095040u);
                                                    if (_e6762_ == 2139095040u) {
                                                        phi_12808_ = true;
                                                    } else {
                                                        phi_12808_ = (_e6762_ == 0u);
                                                    }
                                                    let _e6766_ = phi_12808_;
                                                    let _e6768_ = bitcast<f32>(select(_e6761_, 0u, _e6766_));
                                                    let _e6769_ = (_e3543_ * _e146_);
                                                    if _e136_ {
                                                        let _e7188_ = bitcast<u32>(_e6744_);
                                                        let _e7189_ = (_e7188_ & 2139095040u);
                                                        if (_e7189_ == 2139095040u) {
                                                            phi_12828_ = true;
                                                        } else {
                                                            phi_12828_ = (_e7189_ == 0u);
                                                        }
                                                        let _e7193_ = phi_12828_;
                                                        let _e7195_ = bitcast<f32>(select(_e7188_, 0u, _e7193_));
                                                        let _e7196_ = bitcast<u32>(_e6752_);
                                                        let _e7197_ = (_e7196_ & 2139095040u);
                                                        if (_e7197_ == 2139095040u) {
                                                            phi_12844_ = true;
                                                        } else {
                                                            phi_12844_ = (_e7197_ == 0u);
                                                        }
                                                        let _e7201_ = phi_12844_;
                                                        let _e7203_ = bitcast<f32>(select(_e7196_, 0u, _e7201_));
                                                        let _e7204_ = bitcast<u32>(_e6760_);
                                                        let _e7205_ = (_e7204_ & 2139095040u);
                                                        if (_e7205_ == 2139095040u) {
                                                            phi_12860_ = true;
                                                        } else {
                                                            phi_12860_ = (_e7205_ == 0u);
                                                        }
                                                        let _e7209_ = phi_12860_;
                                                        let _e7211_ = bitcast<f32>(select(_e7204_, 0u, _e7209_));
                                                        let _e7212_ = bitcast<u32>(_e6768_);
                                                        let _e7213_ = (_e7212_ & 2139095040u);
                                                        if (_e7213_ == 2139095040u) {
                                                            phi_12876_ = true;
                                                        } else {
                                                            phi_12876_ = (_e7213_ == 0u);
                                                        }
                                                        let _e7217_ = phi_12876_;
                                                        let _e7219_ = bitcast<f32>(select(_e7212_, 0u, _e7217_));
                                                        let _e7264_ = bitcast<u32>((((_e211_.x * _e7195_) + (_e218_.x * _e7203_)) + ((_e225_.x * _e7211_) + (_e232_.x * _e7219_))));
                                                        let _e7265_ = (_e7264_ & 2139095040u);
                                                        if (_e7265_ == 2139095040u) {
                                                            phi_12936_ = true;
                                                        } else {
                                                            phi_12936_ = (_e7265_ == 0u);
                                                        }
                                                        let _e7269_ = phi_12936_;
                                                        let _e7272_ = bitcast<u32>((((_e211_.y * _e7195_) + (_e218_.y * _e7203_)) + ((_e225_.y * _e7211_) + (_e232_.y * _e7219_))));
                                                        let _e7273_ = (_e7272_ & 2139095040u);
                                                        if (_e7273_ == 2139095040u) {
                                                            phi_12952_ = true;
                                                        } else {
                                                            phi_12952_ = (_e7273_ == 0u);
                                                        }
                                                        let _e7277_ = phi_12952_;
                                                        let _e7280_ = bitcast<u32>((((_e211_.z * _e7195_) + (_e218_.z * _e7203_)) + ((_e225_.z * _e7211_) + (_e232_.z * _e7219_))));
                                                        let _e7281_ = (_e7280_ & 2139095040u);
                                                        if (_e7281_ == 2139095040u) {
                                                            phi_12968_ = true;
                                                        } else {
                                                            phi_12968_ = (_e7281_ == 0u);
                                                        }
                                                        let _e7285_ = phi_12968_;
                                                        let _e7288_ = bitcast<u32>((((_e211_.w * _e7195_) + (_e218_.w * _e7203_)) + ((_e225_.w * _e7211_) + (_e232_.w * _e7219_))));
                                                        let _e7289_ = (_e7288_ & 2139095040u);
                                                        if (_e7289_ == 2139095040u) {
                                                            phi_12984_ = true;
                                                        } else {
                                                            phi_12984_ = (_e7289_ == 0u);
                                                        }
                                                        let _e7293_ = phi_12984_;
                                                        let _e7297_ = (_e6769_ < _e107_);
                                                        if _e7297_ {
                                                            if _e7297_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            outputs.member[_e6769_] = vec4<f32>(bitcast<f32>(select(_e7264_, 0u, _e7269_)), bitcast<f32>(select(_e7272_, 0u, _e7277_)), bitcast<f32>(select(_e7280_, 0u, _e7285_)), bitcast<f32>(select(_e7288_, 0u, _e7293_)));
                                                        }
                                                    } else {
                                                        let _e6779_ = local_17_;
                                                        let _e6783_ = local_18_;
                                                        let _e6787_ = local_19_;
                                                        let _e6791_ = local_20_;
                                                        let _e6799_ = local_21_;
                                                        let _e6803_ = local_22_;
                                                        let _e6807_ = local_23_;
                                                        let _e6811_ = local_24_;
                                                        let _e6818_ = bitcast<u32>((((_e204_.x * _e3957_.member_1_.x) + (_e190_.x * _e6779_.x)) + (_e197_.x * _e6799_.x)));
                                                        let _e6819_ = (_e6818_ & 2139095040u);
                                                        if (_e6819_ == 2139095040u) {
                                                            phi_13055_ = true;
                                                        } else {
                                                            phi_13055_ = (_e6819_ == 0u);
                                                        }
                                                        let _e6823_ = phi_13055_;
                                                        let _e6826_ = bitcast<u32>((((_e204_.y * _e3957_.member_1_.y) + (_e190_.y * _e6783_.y)) + (_e197_.y * _e6803_.y)));
                                                        let _e6827_ = (_e6826_ & 2139095040u);
                                                        if (_e6827_ == 2139095040u) {
                                                            phi_13071_ = true;
                                                        } else {
                                                            phi_13071_ = (_e6827_ == 0u);
                                                        }
                                                        let _e6831_ = phi_13071_;
                                                        let _e6834_ = bitcast<u32>((((_e204_.z * _e3957_.member_1_.z) + (_e190_.z * _e6787_.z)) + (_e197_.z * _e6807_.z)));
                                                        let _e6835_ = (_e6834_ & 2139095040u);
                                                        if (_e6835_ == 2139095040u) {
                                                            phi_13087_ = true;
                                                        } else {
                                                            phi_13087_ = (_e6835_ == 0u);
                                                        }
                                                        let _e6839_ = phi_13087_;
                                                        let _e6842_ = bitcast<u32>((((_e204_.w * _e3957_.member_1_.w) + (_e190_.w * _e6791_.w)) + (_e197_.w * _e6811_.w)));
                                                        let _e6843_ = (_e6842_ & 2139095040u);
                                                        if (_e6843_ == 2139095040u) {
                                                            phi_13103_ = true;
                                                        } else {
                                                            phi_13103_ = (_e6843_ == 0u);
                                                        }
                                                        let _e6847_ = phi_13103_;
                                                        let _e6850_ = bitcast<u32>(_e6744_);
                                                        let _e6851_ = (_e6850_ & 2139095040u);
                                                        if (_e6851_ == 2139095040u) {
                                                            phi_13119_ = true;
                                                        } else {
                                                            phi_13119_ = (_e6851_ == 0u);
                                                        }
                                                        let _e6855_ = phi_13119_;
                                                        let _e6857_ = bitcast<f32>(select(_e6850_, 0u, _e6855_));
                                                        let _e6858_ = bitcast<u32>(_e6752_);
                                                        let _e6859_ = (_e6858_ & 2139095040u);
                                                        if (_e6859_ == 2139095040u) {
                                                            phi_13135_ = true;
                                                        } else {
                                                            phi_13135_ = (_e6859_ == 0u);
                                                        }
                                                        let _e6863_ = phi_13135_;
                                                        let _e6865_ = bitcast<f32>(select(_e6858_, 0u, _e6863_));
                                                        let _e6866_ = bitcast<u32>(_e6760_);
                                                        let _e6867_ = (_e6866_ & 2139095040u);
                                                        if (_e6867_ == 2139095040u) {
                                                            phi_13151_ = true;
                                                        } else {
                                                            phi_13151_ = (_e6867_ == 0u);
                                                        }
                                                        let _e6871_ = phi_13151_;
                                                        let _e6873_ = bitcast<f32>(select(_e6866_, 0u, _e6871_));
                                                        let _e6874_ = bitcast<u32>(_e6768_);
                                                        let _e6875_ = (_e6874_ & 2139095040u);
                                                        if (_e6875_ == 2139095040u) {
                                                            phi_13167_ = true;
                                                        } else {
                                                            phi_13167_ = (_e6875_ == 0u);
                                                        }
                                                        let _e6879_ = phi_13167_;
                                                        let _e6881_ = bitcast<f32>(select(_e6874_, 0u, _e6879_));
                                                        let _e6926_ = bitcast<u32>((((_e211_.x * _e6857_) + (_e218_.x * _e6865_)) + ((_e225_.x * _e6873_) + (_e232_.x * _e6881_))));
                                                        let _e6927_ = (_e6926_ & 2139095040u);
                                                        if (_e6927_ == 2139095040u) {
                                                            phi_13227_ = true;
                                                        } else {
                                                            phi_13227_ = (_e6927_ == 0u);
                                                        }
                                                        let _e6931_ = phi_13227_;
                                                        let _e6933_ = bitcast<f32>(select(_e6926_, 0u, _e6931_));
                                                        let _e6934_ = bitcast<u32>((((_e211_.y * _e6857_) + (_e218_.y * _e6865_)) + ((_e225_.y * _e6873_) + (_e232_.y * _e6881_))));
                                                        let _e6935_ = (_e6934_ & 2139095040u);
                                                        if (_e6935_ == 2139095040u) {
                                                            phi_13243_ = true;
                                                        } else {
                                                            phi_13243_ = (_e6935_ == 0u);
                                                        }
                                                        let _e6939_ = phi_13243_;
                                                        let _e6941_ = bitcast<f32>(select(_e6934_, 0u, _e6939_));
                                                        let _e6942_ = bitcast<u32>((((_e211_.z * _e6857_) + (_e218_.z * _e6865_)) + ((_e225_.z * _e6873_) + (_e232_.z * _e6881_))));
                                                        let _e6943_ = (_e6942_ & 2139095040u);
                                                        if (_e6943_ == 2139095040u) {
                                                            phi_13259_ = true;
                                                        } else {
                                                            phi_13259_ = (_e6943_ == 0u);
                                                        }
                                                        let _e6947_ = phi_13259_;
                                                        let _e6949_ = bitcast<f32>(select(_e6942_, 0u, _e6947_));
                                                        let _e6950_ = bitcast<u32>((((_e211_.w * _e6857_) + (_e218_.w * _e6865_)) + ((_e225_.w * _e6873_) + (_e232_.w * _e6881_))));
                                                        let _e6951_ = (_e6950_ & 2139095040u);
                                                        if (_e6951_ == 2139095040u) {
                                                            phi_13275_ = true;
                                                        } else {
                                                            phi_13275_ = (_e6951_ == 0u);
                                                        }
                                                        let _e6955_ = phi_13275_;
                                                        let _e6957_ = bitcast<f32>(select(_e6950_, 0u, _e6955_));
                                                        let _e6959_ = bitcast<u32>(bitcast<f32>(select(_e6818_, 0u, _e6823_)));
                                                        let _e6960_ = (_e6959_ & 2139095040u);
                                                        if (_e6960_ == 2139095040u) {
                                                            phi_13292_ = true;
                                                        } else {
                                                            phi_13292_ = (_e6960_ == 0u);
                                                        }
                                                        let _e6964_ = phi_13292_;
                                                        let _e6966_ = bitcast<f32>(select(_e6959_, 0u, _e6964_));
                                                        let _e6967_ = bitcast<u32>(bitcast<f32>(select(_e6826_, 0u, _e6831_)));
                                                        let _e6968_ = (_e6967_ & 2139095040u);
                                                        if (_e6968_ == 2139095040u) {
                                                            phi_13308_ = true;
                                                        } else {
                                                            phi_13308_ = (_e6968_ == 0u);
                                                        }
                                                        let _e6972_ = phi_13308_;
                                                        let _e6974_ = bitcast<f32>(select(_e6967_, 0u, _e6972_));
                                                        let _e6975_ = bitcast<u32>(bitcast<f32>(select(_e6834_, 0u, _e6839_)));
                                                        let _e6976_ = (_e6975_ & 2139095040u);
                                                        if (_e6976_ == 2139095040u) {
                                                            phi_13324_ = true;
                                                        } else {
                                                            phi_13324_ = (_e6976_ == 0u);
                                                        }
                                                        let _e6980_ = phi_13324_;
                                                        let _e6982_ = bitcast<f32>(select(_e6975_, 0u, _e6980_));
                                                        let _e6983_ = bitcast<u32>(bitcast<f32>(select(_e6842_, 0u, _e6847_)));
                                                        let _e6984_ = (_e6983_ & 2139095040u);
                                                        if (_e6984_ == 2139095040u) {
                                                            phi_13340_ = true;
                                                        } else {
                                                            phi_13340_ = (_e6984_ == 0u);
                                                        }
                                                        let _e6988_ = phi_13340_;
                                                        let _e6990_ = bitcast<f32>(select(_e6983_, 0u, _e6988_));
                                                        let _e7019_ = bitcast<u32>((((_e211_.x * _e6966_) + (_e218_.x * _e6974_)) + ((_e225_.x * _e6982_) + (_e232_.x * _e6990_))));
                                                        let _e7020_ = (_e7019_ & 2139095040u);
                                                        if (_e7020_ == 2139095040u) {
                                                            phi_13400_ = true;
                                                        } else {
                                                            phi_13400_ = (_e7020_ == 0u);
                                                        }
                                                        let _e7024_ = phi_13400_;
                                                        let _e7026_ = bitcast<f32>(select(_e7019_, 0u, _e7024_));
                                                        let _e7027_ = bitcast<u32>((((_e211_.y * _e6966_) + (_e218_.y * _e6974_)) + ((_e225_.y * _e6982_) + (_e232_.y * _e6990_))));
                                                        let _e7028_ = (_e7027_ & 2139095040u);
                                                        if (_e7028_ == 2139095040u) {
                                                            phi_13416_ = true;
                                                        } else {
                                                            phi_13416_ = (_e7028_ == 0u);
                                                        }
                                                        let _e7032_ = phi_13416_;
                                                        let _e7034_ = bitcast<f32>(select(_e7027_, 0u, _e7032_));
                                                        let _e7035_ = bitcast<u32>((((_e211_.z * _e6966_) + (_e218_.z * _e6974_)) + ((_e225_.z * _e6982_) + (_e232_.z * _e6990_))));
                                                        let _e7036_ = (_e7035_ & 2139095040u);
                                                        if (_e7036_ == 2139095040u) {
                                                            phi_13432_ = true;
                                                        } else {
                                                            phi_13432_ = (_e7036_ == 0u);
                                                        }
                                                        let _e7040_ = phi_13432_;
                                                        let _e7042_ = bitcast<f32>(select(_e7035_, 0u, _e7040_));
                                                        let _e7043_ = bitcast<u32>((((_e211_.w * _e6966_) + (_e218_.w * _e6974_)) + ((_e225_.w * _e6982_) + (_e232_.w * _e6990_))));
                                                        let _e7044_ = (_e7043_ & 2139095040u);
                                                        if (_e7044_ == 2139095040u) {
                                                            phi_13448_ = true;
                                                        } else {
                                                            phi_13448_ = (_e7044_ == 0u);
                                                        }
                                                        let _e7048_ = phi_13448_;
                                                        let _e7050_ = bitcast<f32>(select(_e7043_, 0u, _e7048_));
                                                        let _e7052_ = bitcast<u32>(_e239_.x);
                                                        let _e7053_ = (_e7052_ & 2139095040u);
                                                        let _e7054_ = (_e7053_ == 2139095040u);
                                                        if _e7054_ {
                                                            if ((_e7052_ & 2147483647u) > 2139095040u) {
                                                                phi_13520_ = 0f;
                                                            } else {
                                                                if ((_e7052_ & 2147483648u) == 0u) {
                                                                    phi_13519_ = 2f;
                                                                } else {
                                                                    phi_13519_ = 0f;
                                                                }
                                                                let _e7071_ = phi_13519_;
                                                                phi_13520_ = _e7071_;
                                                            }
                                                            let _e7073_ = phi_13520_;
                                                            phi_13579_ = _e7073_;
                                                        } else {
                                                            if (_e239_.x < 0f) {
                                                                phi_13578_ = 0f;
                                                            } else {
                                                                if (_e239_.x > 2f) {
                                                                    phi_13577_ = 2f;
                                                                } else {
                                                                    if _e7054_ {
                                                                        phi_13571_ = true;
                                                                    } else {
                                                                        phi_13571_ = (_e7053_ == 0u);
                                                                    }
                                                                    let _e7059_ = phi_13571_;
                                                                    phi_13577_ = bitcast<f32>(select(_e7052_, 0u, _e7059_));
                                                                }
                                                                let _e7063_ = phi_13577_;
                                                                phi_13578_ = _e7063_;
                                                            }
                                                            let _e7065_ = phi_13578_;
                                                            phi_13579_ = _e7065_;
                                                        }
                                                        let _e7075_ = phi_13579_;
                                                        if (_e7075_ <= 0f) {
                                                            phi_13748_ = type_27_(vec4<f32>(_e6933_, _e6941_, _e6949_, _e6957_), vec4<f32>(_e7026_, _e7034_, _e7042_, _e7050_));
                                                        } else {
                                                            let _e7081_ = ((_e6933_ + _e7026_) * 0.5f);
                                                            let _e7082_ = ((_e6941_ + _e7034_) * 0.5f);
                                                            let _e7083_ = ((_e6949_ + _e7042_) * 0.5f);
                                                            let _e7084_ = ((_e6957_ + _e7050_) * 0.5f);
                                                            let _e7097_ = bitcast<u32>((_e6933_ + ((_e7081_ - _e6933_) * _e7075_)));
                                                            let _e7098_ = (_e7097_ & 2139095040u);
                                                            if (_e7098_ == 2139095040u) {
                                                                phi_13615_ = true;
                                                            } else {
                                                                phi_13615_ = (_e7098_ == 0u);
                                                            }
                                                            let _e7102_ = phi_13615_;
                                                            let _e7105_ = bitcast<u32>((_e6941_ + ((_e7082_ - _e6941_) * _e7075_)));
                                                            let _e7106_ = (_e7105_ & 2139095040u);
                                                            if (_e7106_ == 2139095040u) {
                                                                phi_13631_ = true;
                                                            } else {
                                                                phi_13631_ = (_e7106_ == 0u);
                                                            }
                                                            let _e7110_ = phi_13631_;
                                                            let _e7113_ = bitcast<u32>((_e6949_ + ((_e7083_ - _e6949_) * _e7075_)));
                                                            let _e7114_ = (_e7113_ & 2139095040u);
                                                            if (_e7114_ == 2139095040u) {
                                                                phi_13647_ = true;
                                                            } else {
                                                                phi_13647_ = (_e7114_ == 0u);
                                                            }
                                                            let _e7118_ = phi_13647_;
                                                            let _e7121_ = bitcast<u32>((_e6957_ + ((_e7084_ - _e6957_) * _e7075_)));
                                                            let _e7122_ = (_e7121_ & 2139095040u);
                                                            if (_e7122_ == 2139095040u) {
                                                                phi_13663_ = true;
                                                            } else {
                                                                phi_13663_ = (_e7122_ == 0u);
                                                            }
                                                            let _e7126_ = phi_13663_;
                                                            let _e7142_ = bitcast<u32>((_e7026_ + ((_e7081_ - _e7026_) * _e7075_)));
                                                            let _e7143_ = (_e7142_ & 2139095040u);
                                                            if (_e7143_ == 2139095040u) {
                                                                phi_13692_ = true;
                                                            } else {
                                                                phi_13692_ = (_e7143_ == 0u);
                                                            }
                                                            let _e7147_ = phi_13692_;
                                                            let _e7150_ = bitcast<u32>((_e7034_ + ((_e7082_ - _e7034_) * _e7075_)));
                                                            let _e7151_ = (_e7150_ & 2139095040u);
                                                            if (_e7151_ == 2139095040u) {
                                                                phi_13708_ = true;
                                                            } else {
                                                                phi_13708_ = (_e7151_ == 0u);
                                                            }
                                                            let _e7155_ = phi_13708_;
                                                            let _e7158_ = bitcast<u32>((_e7042_ + ((_e7083_ - _e7042_) * _e7075_)));
                                                            let _e7159_ = (_e7158_ & 2139095040u);
                                                            if (_e7159_ == 2139095040u) {
                                                                phi_13724_ = true;
                                                            } else {
                                                                phi_13724_ = (_e7159_ == 0u);
                                                            }
                                                            let _e7163_ = phi_13724_;
                                                            let _e7166_ = bitcast<u32>((_e7050_ + ((_e7084_ - _e7050_) * _e7075_)));
                                                            let _e7167_ = (_e7166_ & 2139095040u);
                                                            if (_e7167_ == 2139095040u) {
                                                                phi_13740_ = true;
                                                            } else {
                                                                phi_13740_ = (_e7167_ == 0u);
                                                            }
                                                            let _e7171_ = phi_13740_;
                                                            phi_13748_ = type_27_(vec4<f32>(bitcast<f32>(select(_e7097_, 0u, _e7102_)), bitcast<f32>(select(_e7105_, 0u, _e7110_)), bitcast<f32>(select(_e7113_, 0u, _e7118_)), bitcast<f32>(select(_e7121_, 0u, _e7126_))), vec4<f32>(bitcast<f32>(select(_e7142_, 0u, _e7147_)), bitcast<f32>(select(_e7150_, 0u, _e7155_)), bitcast<f32>(select(_e7158_, 0u, _e7163_)), bitcast<f32>(select(_e7166_, 0u, _e7171_))));
                                                        }
                                                        let _e7178_ = phi_13748_;
                                                        let _e7181_ = (_e6769_ < _e107_);
                                                        if _e7181_ {
                                                            if _e7181_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            outputs.member[_e6769_] = _e7178_.member;
                                                        }
                                                        let _e7184_ = (_e6769_ + 1u);
                                                        let _e7185_ = (_e7184_ < _e107_);
                                                        if _e7185_ {
                                                            if _e7185_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            outputs.member[_e7184_] = _e7178_.member_1_;
                                                        }
                                                    }
                                                    if ((_e134_ & 2u) != 0u) {
                                                        let _e7300_ = (_e3543_ * _e147_);
                                                        let _e7301_ = (_e7300_ < _e109_);
                                                        if _e7301_ {
                                                            if _e7301_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e7305_ = local_25_;
                                                            aux_outputs.member[_e7300_] = _e7305_;
                                                        }
                                                        let _e7306_ = (_e7300_ + 1u);
                                                        let _e7307_ = (_e7306_ < _e109_);
                                                        if _e7307_ {
                                                            if _e7307_ {
                                                            } else {
                                                                phi_15300_ = true;
                                                                break;
                                                            }
                                                            let _e7311_ = local_26_;
                                                            aux_outputs.member[_e7306_] = _e7311_;
                                                        }
                                                        if _e136_ {
                                                        } else {
                                                            let _e7312_ = (_e7300_ + 2u);
                                                            let _e7313_ = (_e7312_ < _e109_);
                                                            if _e7313_ {
                                                                if _e7313_ {
                                                                } else {
                                                                    phi_15300_ = true;
                                                                    break;
                                                                }
                                                                let _e7317_ = local_27_;
                                                                aux_outputs.member[_e7312_] = _e7317_;
                                                            }
                                                            let _e7318_ = (_e7300_ + 3u);
                                                            let _e7319_ = (_e7318_ < _e109_);
                                                            if _e7319_ {
                                                                if _e7319_ {
                                                                } else {
                                                                    phi_15300_ = true;
                                                                    break;
                                                                }
                                                                let _e7323_ = local_28_;
                                                                aux_outputs.member[_e7318_] = _e7323_;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            phi_15301_ = _e6675_;
                                            let _e8519_ = local_55_;
                                            phi_6788_ = _e8519_;
                                            let _e8522_ = local_56_;
                                            phi_6791_ = _e8522_;
                                            let _e8525_ = local_57_;
                                            phi_6793_ = _e8525_;
                                            let _e8528_ = local_58_;
                                            phi_6795_ = _e8528_;
                                            phi_6797_ = (_e3356_ + 1u);
                                        } else {
                                            phi_15301_ = _e3346_;
                                            phi_6788_ = vec4<f32>();
                                            phi_6791_ = vec4<f32>();
                                            phi_6793_ = vec4<f32>();
                                            phi_6795_ = vec4<f32>();
                                            phi_6797_ = u32();
                                        }
                                        let _e7362_ = phi_15301_;
                                        let _e7364_ = phi_6788_;
                                        let _e7366_ = phi_6791_;
                                        let _e7368_ = phi_6793_;
                                        let _e7370_ = phi_6795_;
                                        let _e7372_ = phi_6797_;
                                        phi_14879_ = _e7362_;
                                        phi_6787_ = _e7364_;
                                        phi_6790_ = _e7366_;
                                        phi_6792_ = _e7368_;
                                        phi_6794_ = _e7370_;
                                        phi_6796_ = _e7372_;
                                        phi_15300_ = _e7362_;
                                        if !(_e3357_) {
                                            break;
                                        }
                                    }
                                    let _e7375_ = phi_15300_;
                                    if _e7375_ {
                                        break;
                                    }
                                    if (_e111_ == 0u) {
                                        if _e142_ {
                                        } else {
                                            let _e7378_ = (_e285_ + (_e3315_ * 4u));
                                            let _e7380_ = local_35_;
                                            let _e7382_ = bitcast<u32>(_e7380_.x);
                                            let _e7383_ = (_e7382_ & 2139095040u);
                                            if (_e7383_ == 2139095040u) {
                                                phi_13843_ = true;
                                            } else {
                                                phi_13843_ = (_e7383_ == 0u);
                                            }
                                            let _e7387_ = phi_13843_;
                                            let _e7391_ = local_36_;
                                            let _e7393_ = bitcast<u32>(_e7391_.y);
                                            let _e7394_ = (_e7393_ & 2139095040u);
                                            if (_e7394_ == 2139095040u) {
                                                phi_13860_ = true;
                                            } else {
                                                phi_13860_ = (_e7394_ == 0u);
                                            }
                                            let _e7398_ = phi_13860_;
                                            let _e7402_ = local_37_;
                                            let _e7404_ = bitcast<u32>(_e7402_.z);
                                            let _e7405_ = (_e7404_ & 2139095040u);
                                            if (_e7405_ == 2139095040u) {
                                                phi_13877_ = true;
                                            } else {
                                                phi_13877_ = (_e7405_ == 0u);
                                            }
                                            let _e7409_ = phi_13877_;
                                            let _e7413_ = local_38_;
                                            let _e7415_ = bitcast<u32>(_e7413_.w);
                                            let _e7416_ = (_e7415_ & 2139095040u);
                                            if (_e7416_ == 2139095040u) {
                                                phi_13894_ = true;
                                            } else {
                                                phi_13894_ = (_e7416_ == 0u);
                                            }
                                            let _e7420_ = phi_13894_;
                                            let _e7424_ = (_e7378_ < _e105_);
                                            if _e7424_ {
                                                if _e7424_ {
                                                } else {
                                                    break;
                                                }
                                                tile_checkpoints.member[_e7378_] = vec4<f32>(bitcast<f32>(select(_e7382_, 0u, _e7387_)), bitcast<f32>(select(_e7393_, 0u, _e7398_)), bitcast<f32>(select(_e7404_, 0u, _e7409_)), bitcast<f32>(select(_e7415_, 0u, _e7420_)));
                                            }
                                            let _e7427_ = (_e7378_ + 1u);
                                            let _e7429_ = local_39_;
                                            let _e7431_ = bitcast<u32>(_e7429_.x);
                                            let _e7432_ = (_e7431_ & 2139095040u);
                                            if (_e7432_ == 2139095040u) {
                                                phi_13923_ = true;
                                            } else {
                                                phi_13923_ = (_e7432_ == 0u);
                                            }
                                            let _e7436_ = phi_13923_;
                                            let _e7440_ = local_40_;
                                            let _e7442_ = bitcast<u32>(_e7440_.y);
                                            let _e7443_ = (_e7442_ & 2139095040u);
                                            if (_e7443_ == 2139095040u) {
                                                phi_13940_ = true;
                                            } else {
                                                phi_13940_ = (_e7443_ == 0u);
                                            }
                                            let _e7447_ = phi_13940_;
                                            let _e7451_ = local_41_;
                                            let _e7453_ = bitcast<u32>(_e7451_.z);
                                            let _e7454_ = (_e7453_ & 2139095040u);
                                            if (_e7454_ == 2139095040u) {
                                                phi_13957_ = true;
                                            } else {
                                                phi_13957_ = (_e7454_ == 0u);
                                            }
                                            let _e7458_ = phi_13957_;
                                            let _e7462_ = local_42_;
                                            let _e7464_ = bitcast<u32>(_e7462_.w);
                                            let _e7465_ = (_e7464_ & 2139095040u);
                                            if (_e7465_ == 2139095040u) {
                                                phi_13974_ = true;
                                            } else {
                                                phi_13974_ = (_e7465_ == 0u);
                                            }
                                            let _e7469_ = phi_13974_;
                                            let _e7473_ = (_e7427_ < _e105_);
                                            if _e7473_ {
                                                if _e7473_ {
                                                } else {
                                                    break;
                                                }
                                                tile_checkpoints.member[_e7427_] = vec4<f32>(bitcast<f32>(select(_e7431_, 0u, _e7436_)), bitcast<f32>(select(_e7442_, 0u, _e7447_)), bitcast<f32>(select(_e7453_, 0u, _e7458_)), bitcast<f32>(select(_e7464_, 0u, _e7469_)));
                                            }
                                            if _e136_ {
                                                let _e7574_ = (_e7378_ + 2u);
                                                let _e7575_ = (_e7574_ < _e105_);
                                                if _e7575_ {
                                                    if _e7575_ {
                                                    } else {
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e7574_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e7578_ = (_e7378_ + 3u);
                                                let _e7579_ = (_e7578_ < _e105_);
                                                if _e7579_ {
                                                    if _e7579_ {
                                                    } else {
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e7578_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                            } else {
                                                let _e7476_ = (_e7378_ + 2u);
                                                let _e7478_ = local_43_;
                                                let _e7480_ = bitcast<u32>(_e7478_.x);
                                                let _e7481_ = (_e7480_ & 2139095040u);
                                                if (_e7481_ == 2139095040u) {
                                                    phi_14028_ = true;
                                                } else {
                                                    phi_14028_ = (_e7481_ == 0u);
                                                }
                                                let _e7485_ = phi_14028_;
                                                let _e7489_ = local_44_;
                                                let _e7491_ = bitcast<u32>(_e7489_.y);
                                                let _e7492_ = (_e7491_ & 2139095040u);
                                                if (_e7492_ == 2139095040u) {
                                                    phi_14045_ = true;
                                                } else {
                                                    phi_14045_ = (_e7492_ == 0u);
                                                }
                                                let _e7496_ = phi_14045_;
                                                let _e7500_ = local_45_;
                                                let _e7502_ = bitcast<u32>(_e7500_.z);
                                                let _e7503_ = (_e7502_ & 2139095040u);
                                                if (_e7503_ == 2139095040u) {
                                                    phi_14062_ = true;
                                                } else {
                                                    phi_14062_ = (_e7503_ == 0u);
                                                }
                                                let _e7507_ = phi_14062_;
                                                let _e7511_ = local_46_;
                                                let _e7513_ = bitcast<u32>(_e7511_.w);
                                                let _e7514_ = (_e7513_ & 2139095040u);
                                                if (_e7514_ == 2139095040u) {
                                                    phi_14079_ = true;
                                                } else {
                                                    phi_14079_ = (_e7514_ == 0u);
                                                }
                                                let _e7518_ = phi_14079_;
                                                let _e7522_ = (_e7476_ < _e105_);
                                                if _e7522_ {
                                                    if _e7522_ {
                                                    } else {
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e7476_] = vec4<f32>(bitcast<f32>(select(_e7480_, 0u, _e7485_)), bitcast<f32>(select(_e7491_, 0u, _e7496_)), bitcast<f32>(select(_e7502_, 0u, _e7507_)), bitcast<f32>(select(_e7513_, 0u, _e7518_)));
                                                }
                                                let _e7525_ = (_e7378_ + 3u);
                                                let _e7527_ = local_47_;
                                                let _e7529_ = bitcast<u32>(_e7527_.x);
                                                let _e7530_ = (_e7529_ & 2139095040u);
                                                if (_e7530_ == 2139095040u) {
                                                    phi_14108_ = true;
                                                } else {
                                                    phi_14108_ = (_e7530_ == 0u);
                                                }
                                                let _e7534_ = phi_14108_;
                                                let _e7538_ = local_48_;
                                                let _e7540_ = bitcast<u32>(_e7538_.y);
                                                let _e7541_ = (_e7540_ & 2139095040u);
                                                if (_e7541_ == 2139095040u) {
                                                    phi_14125_ = true;
                                                } else {
                                                    phi_14125_ = (_e7541_ == 0u);
                                                }
                                                let _e7545_ = phi_14125_;
                                                let _e7549_ = local_49_;
                                                let _e7551_ = bitcast<u32>(_e7549_.z);
                                                let _e7552_ = (_e7551_ & 2139095040u);
                                                if (_e7552_ == 2139095040u) {
                                                    phi_14142_ = true;
                                                } else {
                                                    phi_14142_ = (_e7552_ == 0u);
                                                }
                                                let _e7556_ = phi_14142_;
                                                let _e7560_ = local_50_;
                                                let _e7562_ = bitcast<u32>(_e7560_.w);
                                                let _e7563_ = (_e7562_ & 2139095040u);
                                                if (_e7563_ == 2139095040u) {
                                                    phi_14159_ = true;
                                                } else {
                                                    phi_14159_ = (_e7563_ == 0u);
                                                }
                                                let _e7567_ = phi_14159_;
                                                let _e7571_ = (_e7525_ < _e105_);
                                                if _e7571_ {
                                                    if _e7571_ {
                                                    } else {
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e7525_] = vec4<f32>(bitcast<f32>(select(_e7529_, 0u, _e7534_)), bitcast<f32>(select(_e7540_, 0u, _e7545_)), bitcast<f32>(select(_e7551_, 0u, _e7556_)), bitcast<f32>(select(_e7562_, 0u, _e7567_)));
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
fn strip_lm_fwd_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    function_();
    return;
}

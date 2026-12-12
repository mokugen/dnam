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

struct type_20_ {
    member: f32,
    member_1_: f32,
}

struct type_21_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
}

struct type_22_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
}

var<private> wg_id_1_: vec3<u32>;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_14_;
@group(0) @binding(1) 
var<storage> inputs: type_6_;
@group(0) @binding(2) 
var<storage> p_carrier: type_6_;
@group(0) @binding(3) 
var<storage> cell_params: type_6_;
var<workgroup> scan_scratch: array<f32, 512>;
var<workgroup> halo: array<f32, 4>;
@group(0) @binding(4) 
var<storage, read_write> tile_checkpoints: type_6_;
@group(0) @binding(5) 
var<storage, read_write> y_s_outputs: type_6_;
@group(0) @binding(6) 
var<storage, read_write> e_outputs: type_6_;

fn function_() {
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
    var phi_375_: vec4<f32>;
    var phi_388_: vec4<f32>;
    var phi_401_: vec4<f32>;
    var phi_414_: vec4<f32>;
    var phi_427_: vec4<f32>;
    var phi_468_: vec4<f32>;
    var phi_481_: vec4<f32>;
    var phi_494_: vec4<f32>;
    var phi_507_: vec4<f32>;
    var phi_520_: vec4<f32>;
    var phi_533_: vec4<f32>;
    var phi_546_: vec4<f32>;
    var phi_559_: vec4<f32>;
    var phi_9434_: bool;
    var phi_561_: vec4<f32>;
    var phi_564_: vec4<f32>;
    var phi_566_: vec4<f32>;
    var phi_568_: vec4<f32>;
    var phi_570_: vec4<f32>;
    var phi_572_: vec4<f32>;
    var phi_574_: vec4<f32>;
    var phi_576_: vec4<f32>;
    var phi_578_: u32;
    var phi_599_: u32;
    var phi_621_: bool;
    var phi_638_: bool;
    var phi_655_: bool;
    var phi_672_: bool;
    var phi_701_: bool;
    var phi_718_: bool;
    var phi_735_: bool;
    var phi_752_: bool;
    var phi_781_: bool;
    var phi_798_: bool;
    var phi_815_: bool;
    var phi_832_: bool;
    var phi_861_: bool;
    var phi_878_: bool;
    var phi_895_: bool;
    var phi_912_: bool;
    var phi_941_: bool;
    var phi_958_: bool;
    var phi_975_: bool;
    var phi_992_: bool;
    var phi_1021_: bool;
    var phi_1038_: bool;
    var phi_1055_: bool;
    var phi_1072_: bool;
    var phi_1101_: bool;
    var phi_1118_: bool;
    var phi_1135_: bool;
    var phi_1152_: bool;
    var phi_1181_: bool;
    var phi_1198_: bool;
    var phi_1215_: bool;
    var phi_1232_: bool;
    var phi_1266_: vec4<f32>;
    var phi_1267_: vec4<f32>;
    var phi_1286_: vec4<f32>;
    var phi_1287_: vec4<f32>;
    var phi_1288_: vec4<f32>;
    var phi_1311_: vec4<f32>;
    var phi_1312_: vec4<f32>;
    var phi_1314_: vec4<f32>;
    var phi_1315_: bool;
    var phi_1341_: vec4<f32>;
    var phi_1342_: vec4<f32>;
    var phi_1343_: vec4<f32>;
    var phi_1345_: vec4<f32>;
    var phi_1346_: bool;
    var phi_9345_: bool;
    var phi_1352_: vec4<f32>;
    var phi_1355_: vec4<f32>;
    var phi_1357_: vec4<f32>;
    var phi_1359_: vec4<f32>;
    var phi_1361_: vec4<f32>;
    var phi_1363_: vec4<f32>;
    var phi_1365_: vec4<f32>;
    var phi_1367_: vec4<f32>;
    var phi_1369_: vec4<f32>;
    var phi_1371_: vec4<f32>;
    var phi_1373_: vec4<f32>;
    var phi_1375_: vec4<f32>;
    var phi_1377_: u32;
    var phi_1395_: f32;
    var phi_1512_: bool;
    var phi_1518_: f32;
    var phi_1519_: f32;
    var phi_1460_: f32;
    var phi_1461_: f32;
    var phi_1520_: f32;
    var phi_1531_: f32;
    var phi_1649_: bool;
    var phi_1655_: f32;
    var phi_1656_: f32;
    var phi_1597_: f32;
    var phi_1598_: f32;
    var phi_1657_: f32;
    var phi_1668_: f32;
    var phi_1785_: bool;
    var phi_1791_: f32;
    var phi_1792_: f32;
    var phi_1733_: f32;
    var phi_1734_: f32;
    var phi_1793_: f32;
    var phi_1804_: f32;
    var phi_1921_: bool;
    var phi_1927_: f32;
    var phi_1928_: f32;
    var phi_1869_: f32;
    var phi_1870_: f32;
    var phi_1929_: f32;
    var phi_1940_: f32;
    var phi_2057_: bool;
    var phi_2063_: f32;
    var phi_2064_: f32;
    var phi_2005_: f32;
    var phi_2006_: f32;
    var phi_2065_: f32;
    var phi_2076_: f32;
    var phi_2193_: bool;
    var phi_2199_: f32;
    var phi_2200_: f32;
    var phi_2141_: f32;
    var phi_2142_: f32;
    var phi_2201_: f32;
    var phi_2212_: f32;
    var phi_2329_: bool;
    var phi_2335_: f32;
    var phi_2336_: f32;
    var phi_2277_: f32;
    var phi_2278_: f32;
    var phi_2337_: f32;
    var phi_2348_: f32;
    var phi_2465_: bool;
    var phi_2471_: f32;
    var phi_2472_: f32;
    var phi_2413_: f32;
    var phi_2414_: f32;
    var phi_2473_: f32;
    var phi_2484_: f32;
    var phi_2601_: bool;
    var phi_2607_: f32;
    var phi_2608_: f32;
    var phi_2549_: f32;
    var phi_2550_: f32;
    var phi_2609_: f32;
    var phi_2620_: f32;
    var phi_2738_: bool;
    var phi_2744_: f32;
    var phi_2745_: f32;
    var phi_2686_: f32;
    var phi_2687_: f32;
    var phi_2746_: f32;
    var phi_2757_: f32;
    var phi_2875_: bool;
    var phi_2881_: f32;
    var phi_2882_: f32;
    var phi_2823_: f32;
    var phi_2824_: f32;
    var phi_2883_: f32;
    var phi_2894_: f32;
    var phi_3011_: bool;
    var phi_3017_: f32;
    var phi_3018_: f32;
    var phi_2959_: f32;
    var phi_2960_: f32;
    var phi_3019_: f32;
    var phi_3030_: f32;
    var phi_3148_: bool;
    var phi_3154_: f32;
    var phi_3155_: f32;
    var phi_3096_: f32;
    var phi_3097_: f32;
    var phi_3156_: f32;
    var phi_3167_: f32;
    var phi_3284_: bool;
    var phi_3290_: f32;
    var phi_3291_: f32;
    var phi_3232_: f32;
    var phi_3233_: f32;
    var phi_3292_: f32;
    var phi_3303_: f32;
    var phi_3420_: bool;
    var phi_3426_: f32;
    var phi_3427_: f32;
    var phi_3368_: f32;
    var phi_3369_: f32;
    var phi_3428_: f32;
    var phi_3442_: f32;
    var phi_3560_: bool;
    var phi_3566_: f32;
    var phi_3567_: f32;
    var phi_3508_: f32;
    var phi_3509_: f32;
    var phi_3568_: f32;
    var phi_3569_: f32;
    var phi_3586_: f32;
    var phi_3704_: bool;
    var phi_3710_: f32;
    var phi_3711_: f32;
    var phi_3652_: f32;
    var phi_3653_: f32;
    var phi_3712_: f32;
    var phi_3713_: f32;
    var phi_3714_: f32;
    var phi_8888_: bool;
    var phi_8903_: bool;
    var phi_3796_: bool;
    var phi_8918_: bool;
    var phi_8933_: bool;
    var phi_3881_: bool;
    var phi_3899_: f32;
    var phi_3900_: f32;
    var phi_3901_: f32;
    var phi_3902_: f32;
    var phi_3913_: f32;
    var phi_3924_: f32;
    var phi_3935_: f32;
    var phi_3946_: f32;
    var phi_3957_: f32;
    var phi_3968_: type_20_;
    var phi_3987_: u32;
    var phi_3990_: type_20_;
    var phi_4028_: type_20_;
    var phi_3988_: u32;
    var phi_3991_: type_20_;
    var phi_9238_: bool;
    var local: type_20_;
    var local_1_: type_20_;
    var phi_4062_: bool;
    var phi_4077_: u32;
    var phi_4105_: bool;
    var phi_4111_: f32;
    var phi_4229_: bool;
    var phi_4235_: f32;
    var phi_4236_: f32;
    var phi_4177_: f32;
    var phi_4178_: f32;
    var phi_4237_: f32;
    var phi_4355_: bool;
    var phi_4361_: f32;
    var phi_4362_: f32;
    var phi_4303_: f32;
    var phi_4304_: f32;
    var phi_4363_: f32;
    var phi_4484_: bool;
    var phi_4490_: f32;
    var phi_4491_: f32;
    var phi_4432_: f32;
    var phi_4433_: f32;
    var phi_4492_: f32;
    var phi_4609_: bool;
    var phi_4615_: f32;
    var phi_4616_: f32;
    var phi_4557_: f32;
    var phi_4558_: f32;
    var phi_4617_: f32;
    var phi_4655_: u32;
    var phi_4676_: f32;
    var phi_4677_: f32;
    var phi_4678_: f32;
    var phi_4679_: bool;
    var phi_4808_: bool;
    var phi_4814_: f32;
    var phi_4815_: f32;
    var phi_4756_: f32;
    var phi_4757_: f32;
    var phi_4816_: f32;
    var phi_4968_: bool;
    var phi_4974_: f32;
    var phi_4975_: f32;
    var phi_4916_: f32;
    var phi_4917_: f32;
    var phi_4976_: f32;
    var phi_4977_: f32;
    var phi_5095_: bool;
    var phi_5101_: f32;
    var phi_5102_: f32;
    var phi_5043_: f32;
    var phi_5044_: f32;
    var phi_5103_: f32;
    var phi_5138_: u32;
    var phi_5139_: u32;
    var phi_5274_: bool;
    var phi_5280_: f32;
    var phi_5281_: f32;
    var phi_5222_: f32;
    var phi_5223_: f32;
    var phi_5282_: f32;
    var phi_5324_: f32;
    var phi_5341_: f32;
    var phi_5355_: f32;
    var phi_5370_: f32;
    var phi_8948_: bool;
    var phi_8963_: bool;
    var phi_8978_: bool;
    var phi_5576_: f32;
    var phi_5577_: f32;
    var phi_8993_: bool;
    var phi_9008_: bool;
    var phi_9023_: bool;
    var phi_9038_: bool;
    var phi_9053_: bool;
    var phi_5772_: f32;
    var phi_9072_: f32;
    var phi_9087_: f32;
    var phi_5789_: bool;
    var phi_5796_: type_21_;
    var phi_5797_: type_21_;
    var phi_5798_: bool;
    var phi_5803_: type_21_;
    var phi_5732_: bool;
    var phi_5804_: type_21_;
    var phi_5805_: type_21_;
    var phi_5806_: bool;
    var phi_5810_: type_21_;
    var phi_5811_: type_21_;
    var phi_5812_: bool;
    var phi_5816_: type_21_;
    var phi_5822_: f32;
    var phi_5835_: bool;
    var phi_5841_: f32;
    var phi_5948_: bool;
    var phi_5954_: f32;
    var phi_5865_: bool;
    var phi_5887_: f32;
    var phi_5901_: f32;
    var phi_5921_: bool;
    var phi_5927_: f32;
    var phi_5956_: type_22_;
    var phi_5973_: vec4<f32>;
    var phi_5984_: vec4<f32>;
    var phi_5995_: vec4<f32>;
    var phi_6006_: vec4<f32>;
    var phi_6017_: vec4<f32>;
    var phi_6028_: vec4<f32>;
    var phi_6042_: f32;
    var phi_6053_: f32;
    var phi_6064_: f32;
    var phi_6075_: f32;
    var phi_6086_: f32;
    var phi_6097_: type_20_;
    var phi_6116_: u32;
    var phi_6119_: type_20_;
    var phi_6157_: type_20_;
    var phi_6117_: u32;
    var phi_6120_: type_20_;
    var phi_9703_: bool;
    var local_2_: type_20_;
    var local_3_: type_20_;
    var phi_6191_: bool;
    var phi_6206_: u32;
    var phi_6234_: bool;
    var phi_6240_: f32;
    var phi_6358_: bool;
    var phi_6364_: f32;
    var phi_6365_: f32;
    var phi_6306_: f32;
    var phi_6307_: f32;
    var phi_6366_: f32;
    var phi_6484_: bool;
    var phi_6490_: f32;
    var phi_6491_: f32;
    var phi_6432_: f32;
    var phi_6433_: f32;
    var phi_6492_: f32;
    var phi_6613_: bool;
    var phi_6619_: f32;
    var phi_6620_: f32;
    var phi_6561_: f32;
    var phi_6562_: f32;
    var phi_6621_: f32;
    var phi_6738_: bool;
    var phi_6744_: f32;
    var phi_6745_: f32;
    var phi_6686_: f32;
    var phi_6687_: f32;
    var phi_6746_: f32;
    var phi_6784_: u32;
    var phi_6805_: f32;
    var phi_6806_: f32;
    var phi_6807_: f32;
    var phi_6808_: bool;
    var phi_6937_: bool;
    var phi_6943_: f32;
    var phi_6944_: f32;
    var phi_6885_: f32;
    var phi_6886_: f32;
    var phi_6945_: f32;
    var phi_7097_: bool;
    var phi_7103_: f32;
    var phi_7104_: f32;
    var phi_7045_: f32;
    var phi_7046_: f32;
    var phi_7105_: f32;
    var phi_7106_: f32;
    var phi_7224_: bool;
    var phi_7230_: f32;
    var phi_7231_: f32;
    var phi_7172_: f32;
    var phi_7173_: f32;
    var phi_7232_: f32;
    var phi_7267_: u32;
    var phi_7268_: u32;
    var phi_7403_: bool;
    var phi_7409_: f32;
    var phi_7410_: f32;
    var phi_7351_: f32;
    var phi_7352_: f32;
    var phi_7411_: f32;
    var phi_7453_: f32;
    var phi_7470_: f32;
    var phi_7484_: f32;
    var phi_7499_: f32;
    var phi_9098_: bool;
    var phi_9113_: bool;
    var phi_9128_: bool;
    var phi_7705_: f32;
    var phi_7706_: f32;
    var phi_9143_: bool;
    var phi_9158_: bool;
    var phi_9173_: bool;
    var phi_9188_: bool;
    var phi_9203_: bool;
    var phi_7901_: f32;
    var phi_9222_: f32;
    var phi_9237_: f32;
    var phi_7918_: bool;
    var phi_7925_: type_21_;
    var phi_7926_: type_21_;
    var phi_7927_: bool;
    var phi_7932_: type_21_;
    var phi_7861_: bool;
    var phi_7933_: type_21_;
    var phi_7934_: type_21_;
    var phi_7935_: bool;
    var phi_7939_: type_21_;
    var phi_7940_: type_21_;
    var phi_7941_: bool;
    var phi_7945_: type_21_;
    var phi_7951_: f32;
    var phi_7964_: bool;
    var phi_7970_: f32;
    var phi_8077_: bool;
    var phi_8083_: f32;
    var phi_7994_: bool;
    var phi_8016_: f32;
    var phi_8030_: f32;
    var phi_8050_: bool;
    var phi_8056_: f32;
    var phi_8085_: type_22_;
    var phi_8102_: vec4<f32>;
    var phi_8113_: vec4<f32>;
    var phi_8124_: vec4<f32>;
    var phi_8135_: vec4<f32>;
    var phi_8146_: vec4<f32>;
    var phi_8157_: vec4<f32>;
    var phi_9953_: bool;
    var phi_8158_: vec4<f32>;
    var phi_8159_: vec4<f32>;
    var phi_8160_: vec4<f32>;
    var phi_8161_: vec4<f32>;
    var phi_8162_: vec4<f32>;
    var phi_8163_: vec4<f32>;
    var phi_9952_: bool;
    var phi_1353_: vec4<f32>;
    var phi_1356_: vec4<f32>;
    var phi_1358_: vec4<f32>;
    var phi_1360_: vec4<f32>;
    var phi_1362_: vec4<f32>;
    var phi_1364_: vec4<f32>;
    var phi_1366_: vec4<f32>;
    var phi_1368_: vec4<f32>;
    var phi_1370_: vec4<f32>;
    var phi_1372_: vec4<f32>;
    var phi_1374_: vec4<f32>;
    var phi_1376_: vec4<f32>;
    var phi_1378_: u32;
    var phi_9951_: bool;
    var local_4_: vec4<f32>;
    var local_5_: vec4<f32>;
    var local_6_: vec4<f32>;
    var local_7_: vec4<f32>;
    var phi_10193_: bool;
    var phi_562_: vec4<f32>;
    var phi_565_: vec4<f32>;
    var phi_567_: vec4<f32>;
    var phi_569_: vec4<f32>;
    var phi_571_: vec4<f32>;
    var phi_573_: vec4<f32>;
    var phi_575_: vec4<f32>;
    var phi_577_: vec4<f32>;
    var phi_579_: u32;
    var phi_10192_: bool;
    var local_8_: vec4<f32>;
    var phi_8231_: bool;
    var local_9_: vec4<f32>;
    var phi_8248_: bool;
    var local_10_: vec4<f32>;
    var phi_8265_: bool;
    var local_11_: vec4<f32>;
    var phi_8282_: bool;
    var local_12_: vec4<f32>;
    var phi_8311_: bool;
    var local_13_: vec4<f32>;
    var phi_8328_: bool;
    var local_14_: vec4<f32>;
    var phi_8345_: bool;
    var local_15_: vec4<f32>;
    var phi_8362_: bool;
    var local_16_: vec4<f32>;
    var phi_8391_: bool;
    var local_17_: vec4<f32>;
    var phi_8408_: bool;
    var local_18_: vec4<f32>;
    var phi_8425_: bool;
    var local_19_: vec4<f32>;
    var phi_8442_: bool;
    var local_20_: vec4<f32>;
    var phi_8471_: bool;
    var local_21_: vec4<f32>;
    var phi_8488_: bool;
    var local_22_: vec4<f32>;
    var phi_8505_: bool;
    var local_23_: vec4<f32>;
    var phi_8522_: bool;
    var local_24_: vec4<f32>;
    var phi_8551_: bool;
    var local_25_: vec4<f32>;
    var phi_8568_: bool;
    var local_26_: vec4<f32>;
    var phi_8585_: bool;
    var local_27_: vec4<f32>;
    var phi_8602_: bool;
    var local_28_: vec4<f32>;
    var phi_8631_: bool;
    var local_29_: vec4<f32>;
    var phi_8648_: bool;
    var local_30_: vec4<f32>;
    var phi_8665_: bool;
    var local_31_: vec4<f32>;
    var phi_8682_: bool;
    var local_32_: vec4<f32>;
    var phi_8711_: bool;
    var local_33_: vec4<f32>;
    var phi_8728_: bool;
    var local_34_: vec4<f32>;
    var phi_8745_: bool;
    var local_35_: vec4<f32>;
    var phi_8762_: bool;
    var local_36_: vec4<f32>;
    var phi_8791_: bool;
    var local_37_: vec4<f32>;
    var phi_8808_: bool;
    var local_38_: vec4<f32>;
    var phi_8825_: bool;
    var local_39_: vec4<f32>;
    var phi_8842_: bool;
    var local_40_: vec4<f32>;
    var local_41_: vec4<f32>;
    var local_42_: vec4<f32>;
    var local_43_: vec4<f32>;
    var local_44_: vec4<f32>;
    var local_45_: vec4<f32>;
    var local_46_: vec4<f32>;
    var local_47_: vec4<f32>;

    switch bitcast<i32>(0u) {
        default: {
            let _e116_ = wg_id_1_;
            let _e117_ = local_id_1_;
            let _e119_ = arrayLength((&inputs.member));
            let _e121_ = arrayLength((&p_carrier.member));
            let _e123_ = arrayLength((&cell_params.member));
            let _e125_ = arrayLength((&tile_checkpoints.member));
            let _e127_ = arrayLength((&y_s_outputs.member));
            let _e129_ = arrayLength((&e_outputs.member));
            let _e131_ = (_e117_.x & 255u);
            let _e136_ = uniforms.member.member_2_;
            let _e139_ = uniforms.member.member_3_;
            let _e142_ = uniforms.member.member;
            let _e145_ = uniforms.member.member_1_;
            if (_e116_.y >= _e136_) {
            } else {
                if (_e116_.z >= _e139_) {
                } else {
                    if (_e145_ == 0u) {
                    } else {
                        if (_e142_ == 0u) {
                        } else {
                            let _e151_ = ((_e116_.z * _e136_) + _e116_.y);
                            let _e154_ = uniforms.member.member_6_;
                            let _e156_ = ((_e154_ & 1u) != 0u);
                            let _e158_ = ((_e154_ & 2u) != 0u);
                            let _e160_ = ((_e154_ & 4u) != 0u);
                            let _e162_ = (_e151_ * 16u);
                            let _e163_ = (_e162_ < _e123_);
                            if _e163_ {
                                if _e163_ {
                                } else {
                                    break;
                                }
                                let _e166_ = cell_params.member[_e162_];
                                phi_245_ = _e166_;
                            } else {
                                phi_245_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e168_ = phi_245_;
                            let _e169_ = (_e162_ + 1u);
                            let _e170_ = (_e169_ < _e123_);
                            if _e170_ {
                                if _e170_ {
                                } else {
                                    break;
                                }
                                let _e173_ = cell_params.member[_e169_];
                                phi_258_ = _e173_;
                            } else {
                                phi_258_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e175_ = phi_258_;
                            let _e176_ = (_e162_ + 2u);
                            let _e177_ = (_e176_ < _e123_);
                            if _e177_ {
                                if _e177_ {
                                } else {
                                    break;
                                }
                                let _e180_ = cell_params.member[_e176_];
                                phi_271_ = _e180_;
                            } else {
                                phi_271_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e182_ = phi_271_;
                            let _e183_ = (_e162_ + 3u);
                            let _e184_ = (_e183_ < _e123_);
                            if _e184_ {
                                if _e184_ {
                                } else {
                                    break;
                                }
                                let _e187_ = cell_params.member[_e183_];
                                phi_284_ = _e187_;
                            } else {
                                phi_284_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e189_ = phi_284_;
                            let _e190_ = (_e162_ + 4u);
                            let _e191_ = (_e190_ < _e123_);
                            if _e191_ {
                                if _e191_ {
                                } else {
                                    break;
                                }
                                let _e194_ = cell_params.member[_e190_];
                                phi_297_ = _e194_;
                            } else {
                                phi_297_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e196_ = phi_297_;
                            let _e197_ = (_e162_ + 5u);
                            let _e198_ = (_e197_ < _e123_);
                            if _e198_ {
                                if _e198_ {
                                } else {
                                    break;
                                }
                                let _e201_ = cell_params.member[_e197_];
                                phi_310_ = _e201_;
                            } else {
                                phi_310_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e203_ = phi_310_;
                            let _e204_ = (_e162_ + 6u);
                            let _e205_ = (_e204_ < _e123_);
                            if _e205_ {
                                if _e205_ {
                                } else {
                                    break;
                                }
                                let _e208_ = cell_params.member[_e204_];
                                phi_323_ = _e208_;
                            } else {
                                phi_323_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e210_ = phi_323_;
                            let _e211_ = (_e162_ + 7u);
                            let _e212_ = (_e211_ < _e123_);
                            if _e212_ {
                                if _e212_ {
                                } else {
                                    break;
                                }
                                let _e215_ = cell_params.member[_e211_];
                                phi_336_ = _e215_;
                            } else {
                                phi_336_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e217_ = phi_336_;
                            let _e218_ = (_e162_ + 8u);
                            let _e219_ = (_e218_ < _e123_);
                            if _e219_ {
                                if _e219_ {
                                } else {
                                    break;
                                }
                                let _e222_ = cell_params.member[_e218_];
                                phi_349_ = _e222_;
                            } else {
                                phi_349_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e224_ = phi_349_;
                            let _e225_ = (_e162_ + 9u);
                            let _e226_ = (_e225_ < _e123_);
                            if _e226_ {
                                if _e226_ {
                                } else {
                                    break;
                                }
                                let _e229_ = cell_params.member[_e225_];
                                phi_362_ = _e229_;
                            } else {
                                phi_362_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e231_ = phi_362_;
                            let _e232_ = (_e162_ + 10u);
                            let _e233_ = (_e232_ < _e123_);
                            if _e233_ {
                                if _e233_ {
                                } else {
                                    break;
                                }
                                let _e236_ = cell_params.member[_e232_];
                                phi_375_ = _e236_;
                            } else {
                                phi_375_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e238_ = phi_375_;
                            let _e239_ = (_e162_ + 11u);
                            let _e240_ = (_e239_ < _e123_);
                            if _e240_ {
                                if _e240_ {
                                } else {
                                    break;
                                }
                                let _e243_ = cell_params.member[_e239_];
                                phi_388_ = _e243_;
                            } else {
                                phi_388_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e245_ = phi_388_;
                            let _e246_ = (_e162_ + 12u);
                            let _e247_ = (_e246_ < _e123_);
                            if _e247_ {
                                if _e247_ {
                                } else {
                                    break;
                                }
                                let _e250_ = cell_params.member[_e246_];
                                phi_401_ = _e250_;
                            } else {
                                phi_401_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e252_ = phi_401_;
                            let _e253_ = (_e162_ + 13u);
                            let _e254_ = (_e253_ < _e123_);
                            if _e254_ {
                                if _e254_ {
                                } else {
                                    break;
                                }
                                let _e257_ = cell_params.member[_e253_];
                                phi_414_ = _e257_;
                            } else {
                                phi_414_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e259_ = phi_414_;
                            let _e260_ = (_e162_ + 14u);
                            let _e261_ = (_e260_ < _e123_);
                            if _e261_ {
                                if _e261_ {
                                } else {
                                    break;
                                }
                                let _e264_ = cell_params.member[_e260_];
                                phi_427_ = _e264_;
                            } else {
                                phi_427_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e266_ = phi_427_;
                            let _e269_ = ((_e151_ * (_e145_ + 1u)) * 8u);
                            let _e272_ = uniforms.member.member_5_;
                            let _e274_ = select(_e272_, _e145_, (_e272_ == 0u));
                            let _e277_ = uniforms.member.member_4_;
                            let _e280_ = (_e277_ + (_e116_.x * _e274_));
                            if (_e280_ >= _e145_) {
                            } else {
                                let _e282_ = (_e280_ + _e274_);
                                let _e284_ = select(_e145_, _e282_, (_e282_ < _e145_));
                                let _e286_ = (_e269_ + (_e280_ * 8u));
                                let _e287_ = (_e286_ < _e125_);
                                if _e287_ {
                                    if _e287_ {
                                    } else {
                                        break;
                                    }
                                    let _e290_ = tile_checkpoints.member[_e286_];
                                    phi_468_ = _e290_;
                                } else {
                                    phi_468_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e292_ = phi_468_;
                                let _e293_ = (_e286_ + 1u);
                                let _e294_ = (_e293_ < _e125_);
                                if _e294_ {
                                    if _e294_ {
                                    } else {
                                        break;
                                    }
                                    let _e297_ = tile_checkpoints.member[_e293_];
                                    phi_481_ = _e297_;
                                } else {
                                    phi_481_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e299_ = phi_481_;
                                let _e300_ = (_e286_ + 2u);
                                let _e301_ = (_e300_ < _e125_);
                                if _e301_ {
                                    if _e301_ {
                                    } else {
                                        break;
                                    }
                                    let _e304_ = tile_checkpoints.member[_e300_];
                                    phi_494_ = _e304_;
                                } else {
                                    phi_494_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e306_ = phi_494_;
                                let _e307_ = (_e286_ + 3u);
                                let _e308_ = (_e307_ < _e125_);
                                if _e308_ {
                                    if _e308_ {
                                    } else {
                                        break;
                                    }
                                    let _e311_ = tile_checkpoints.member[_e307_];
                                    phi_507_ = _e311_;
                                } else {
                                    phi_507_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e313_ = phi_507_;
                                let _e314_ = (_e286_ + 4u);
                                let _e315_ = (_e314_ < _e125_);
                                if _e315_ {
                                    if _e315_ {
                                    } else {
                                        break;
                                    }
                                    let _e318_ = tile_checkpoints.member[_e314_];
                                    phi_520_ = _e318_;
                                } else {
                                    phi_520_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e320_ = phi_520_;
                                let _e321_ = (_e286_ + 5u);
                                let _e322_ = (_e321_ < _e125_);
                                if _e322_ {
                                    if _e322_ {
                                    } else {
                                        break;
                                    }
                                    let _e325_ = tile_checkpoints.member[_e321_];
                                    phi_533_ = _e325_;
                                } else {
                                    phi_533_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e327_ = phi_533_;
                                let _e328_ = (_e286_ + 6u);
                                let _e329_ = (_e328_ < _e125_);
                                if _e329_ {
                                    if _e329_ {
                                    } else {
                                        break;
                                    }
                                    let _e332_ = tile_checkpoints.member[_e328_];
                                    phi_546_ = _e332_;
                                } else {
                                    phi_546_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e334_ = phi_546_;
                                let _e335_ = (_e286_ + 7u);
                                let _e336_ = (_e335_ < _e125_);
                                if _e336_ {
                                    if _e336_ {
                                    } else {
                                        break;
                                    }
                                    let _e339_ = tile_checkpoints.member[_e335_];
                                    phi_559_ = _e339_;
                                } else {
                                    phi_559_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e341_ = phi_559_;
                                phi_9434_ = false;
                                phi_561_ = _e341_;
                                phi_564_ = _e334_;
                                phi_566_ = _e327_;
                                phi_568_ = _e320_;
                                phi_570_ = _e313_;
                                phi_572_ = _e306_;
                                phi_574_ = _e299_;
                                phi_576_ = _e292_;
                                phi_578_ = _e280_;
                                loop {
                                    let _e343_ = phi_9434_;
                                    let _e345_ = phi_561_;
                                    let _e347_ = phi_564_;
                                    let _e349_ = phi_566_;
                                    let _e351_ = phi_568_;
                                    let _e353_ = phi_570_;
                                    let _e355_ = phi_572_;
                                    let _e357_ = phi_574_;
                                    let _e359_ = phi_576_;
                                    let _e361_ = phi_578_;
                                    local_8_ = _e359_;
                                    local_9_ = _e359_;
                                    local_10_ = _e359_;
                                    local_11_ = _e359_;
                                    local_12_ = _e357_;
                                    local_13_ = _e357_;
                                    local_14_ = _e357_;
                                    local_15_ = _e357_;
                                    local_16_ = _e355_;
                                    local_17_ = _e355_;
                                    local_18_ = _e355_;
                                    local_19_ = _e355_;
                                    local_20_ = _e353_;
                                    local_21_ = _e353_;
                                    local_22_ = _e353_;
                                    local_23_ = _e353_;
                                    local_24_ = _e351_;
                                    local_25_ = _e351_;
                                    local_26_ = _e351_;
                                    local_27_ = _e351_;
                                    local_28_ = _e349_;
                                    local_29_ = _e349_;
                                    local_30_ = _e349_;
                                    local_31_ = _e349_;
                                    local_32_ = _e347_;
                                    local_33_ = _e347_;
                                    local_34_ = _e347_;
                                    local_35_ = _e347_;
                                    local_36_ = _e345_;
                                    local_37_ = _e345_;
                                    local_38_ = _e345_;
                                    local_39_ = _e345_;
                                    let _e362_ = (_e361_ < _e284_);
                                    if _e362_ {
                                        let _e363_ = (_e361_ * 256u);
                                        let _e364_ = (_e363_ + _e131_);
                                        let _e365_ = (_e364_ < _e142_);
                                        if (_e363_ >= _e142_) {
                                            phi_599_ = 0u;
                                        } else {
                                            let _e367_ = (_e142_ - _e363_);
                                            phi_599_ = select(_e367_, 256u, (_e367_ > 256u));
                                        }
                                        let _e371_ = phi_599_;
                                        if (_e361_ > _e280_) {
                                            if (_e131_ == 0u) {
                                                let _e375_ = (_e269_ + (_e361_ * 8u));
                                                let _e377_ = bitcast<u32>(_e359_.x);
                                                let _e378_ = (_e377_ & 2139095040u);
                                                if (_e378_ == 2139095040u) {
                                                    phi_621_ = true;
                                                } else {
                                                    phi_621_ = (_e378_ == 0u);
                                                }
                                                let _e382_ = phi_621_;
                                                let _e386_ = bitcast<u32>(_e359_.y);
                                                let _e387_ = (_e386_ & 2139095040u);
                                                if (_e387_ == 2139095040u) {
                                                    phi_638_ = true;
                                                } else {
                                                    phi_638_ = (_e387_ == 0u);
                                                }
                                                let _e391_ = phi_638_;
                                                let _e395_ = bitcast<u32>(_e359_.z);
                                                let _e396_ = (_e395_ & 2139095040u);
                                                if (_e396_ == 2139095040u) {
                                                    phi_655_ = true;
                                                } else {
                                                    phi_655_ = (_e396_ == 0u);
                                                }
                                                let _e400_ = phi_655_;
                                                let _e404_ = bitcast<u32>(_e359_.w);
                                                let _e405_ = (_e404_ & 2139095040u);
                                                if (_e405_ == 2139095040u) {
                                                    phi_672_ = true;
                                                } else {
                                                    phi_672_ = (_e405_ == 0u);
                                                }
                                                let _e409_ = phi_672_;
                                                let _e413_ = (_e375_ < _e125_);
                                                if _e413_ {
                                                    if _e413_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e375_] = vec4<f32>(bitcast<f32>(select(_e377_, 0u, _e382_)), bitcast<f32>(select(_e386_, 0u, _e391_)), bitcast<f32>(select(_e395_, 0u, _e400_)), bitcast<f32>(select(_e404_, 0u, _e409_)));
                                                }
                                                let _e416_ = (_e375_ + 1u);
                                                let _e418_ = bitcast<u32>(_e357_.x);
                                                let _e419_ = (_e418_ & 2139095040u);
                                                if (_e419_ == 2139095040u) {
                                                    phi_701_ = true;
                                                } else {
                                                    phi_701_ = (_e419_ == 0u);
                                                }
                                                let _e423_ = phi_701_;
                                                let _e427_ = bitcast<u32>(_e357_.y);
                                                let _e428_ = (_e427_ & 2139095040u);
                                                if (_e428_ == 2139095040u) {
                                                    phi_718_ = true;
                                                } else {
                                                    phi_718_ = (_e428_ == 0u);
                                                }
                                                let _e432_ = phi_718_;
                                                let _e436_ = bitcast<u32>(_e357_.z);
                                                let _e437_ = (_e436_ & 2139095040u);
                                                if (_e437_ == 2139095040u) {
                                                    phi_735_ = true;
                                                } else {
                                                    phi_735_ = (_e437_ == 0u);
                                                }
                                                let _e441_ = phi_735_;
                                                let _e445_ = bitcast<u32>(_e357_.w);
                                                let _e446_ = (_e445_ & 2139095040u);
                                                if (_e446_ == 2139095040u) {
                                                    phi_752_ = true;
                                                } else {
                                                    phi_752_ = (_e446_ == 0u);
                                                }
                                                let _e450_ = phi_752_;
                                                let _e454_ = (_e416_ < _e125_);
                                                if _e454_ {
                                                    if _e454_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e416_] = vec4<f32>(bitcast<f32>(select(_e418_, 0u, _e423_)), bitcast<f32>(select(_e427_, 0u, _e432_)), bitcast<f32>(select(_e436_, 0u, _e441_)), bitcast<f32>(select(_e445_, 0u, _e450_)));
                                                }
                                                let _e457_ = (_e375_ + 2u);
                                                let _e459_ = bitcast<u32>(_e355_.x);
                                                let _e460_ = (_e459_ & 2139095040u);
                                                if (_e460_ == 2139095040u) {
                                                    phi_781_ = true;
                                                } else {
                                                    phi_781_ = (_e460_ == 0u);
                                                }
                                                let _e464_ = phi_781_;
                                                let _e468_ = bitcast<u32>(_e355_.y);
                                                let _e469_ = (_e468_ & 2139095040u);
                                                if (_e469_ == 2139095040u) {
                                                    phi_798_ = true;
                                                } else {
                                                    phi_798_ = (_e469_ == 0u);
                                                }
                                                let _e473_ = phi_798_;
                                                let _e477_ = bitcast<u32>(_e355_.z);
                                                let _e478_ = (_e477_ & 2139095040u);
                                                if (_e478_ == 2139095040u) {
                                                    phi_815_ = true;
                                                } else {
                                                    phi_815_ = (_e478_ == 0u);
                                                }
                                                let _e482_ = phi_815_;
                                                let _e486_ = bitcast<u32>(_e355_.w);
                                                let _e487_ = (_e486_ & 2139095040u);
                                                if (_e487_ == 2139095040u) {
                                                    phi_832_ = true;
                                                } else {
                                                    phi_832_ = (_e487_ == 0u);
                                                }
                                                let _e491_ = phi_832_;
                                                let _e495_ = (_e457_ < _e125_);
                                                if _e495_ {
                                                    if _e495_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e457_] = vec4<f32>(bitcast<f32>(select(_e459_, 0u, _e464_)), bitcast<f32>(select(_e468_, 0u, _e473_)), bitcast<f32>(select(_e477_, 0u, _e482_)), bitcast<f32>(select(_e486_, 0u, _e491_)));
                                                }
                                                let _e498_ = (_e375_ + 3u);
                                                let _e500_ = bitcast<u32>(_e353_.x);
                                                let _e501_ = (_e500_ & 2139095040u);
                                                if (_e501_ == 2139095040u) {
                                                    phi_861_ = true;
                                                } else {
                                                    phi_861_ = (_e501_ == 0u);
                                                }
                                                let _e505_ = phi_861_;
                                                let _e509_ = bitcast<u32>(_e353_.y);
                                                let _e510_ = (_e509_ & 2139095040u);
                                                if (_e510_ == 2139095040u) {
                                                    phi_878_ = true;
                                                } else {
                                                    phi_878_ = (_e510_ == 0u);
                                                }
                                                let _e514_ = phi_878_;
                                                let _e518_ = bitcast<u32>(_e353_.z);
                                                let _e519_ = (_e518_ & 2139095040u);
                                                if (_e519_ == 2139095040u) {
                                                    phi_895_ = true;
                                                } else {
                                                    phi_895_ = (_e519_ == 0u);
                                                }
                                                let _e523_ = phi_895_;
                                                let _e527_ = bitcast<u32>(_e353_.w);
                                                let _e528_ = (_e527_ & 2139095040u);
                                                if (_e528_ == 2139095040u) {
                                                    phi_912_ = true;
                                                } else {
                                                    phi_912_ = (_e528_ == 0u);
                                                }
                                                let _e532_ = phi_912_;
                                                let _e536_ = (_e498_ < _e125_);
                                                if _e536_ {
                                                    if _e536_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e498_] = vec4<f32>(bitcast<f32>(select(_e500_, 0u, _e505_)), bitcast<f32>(select(_e509_, 0u, _e514_)), bitcast<f32>(select(_e518_, 0u, _e523_)), bitcast<f32>(select(_e527_, 0u, _e532_)));
                                                }
                                                let _e539_ = (_e375_ + 4u);
                                                let _e541_ = bitcast<u32>(_e351_.x);
                                                let _e542_ = (_e541_ & 2139095040u);
                                                if (_e542_ == 2139095040u) {
                                                    phi_941_ = true;
                                                } else {
                                                    phi_941_ = (_e542_ == 0u);
                                                }
                                                let _e546_ = phi_941_;
                                                let _e550_ = bitcast<u32>(_e351_.y);
                                                let _e551_ = (_e550_ & 2139095040u);
                                                if (_e551_ == 2139095040u) {
                                                    phi_958_ = true;
                                                } else {
                                                    phi_958_ = (_e551_ == 0u);
                                                }
                                                let _e555_ = phi_958_;
                                                let _e559_ = bitcast<u32>(_e351_.z);
                                                let _e560_ = (_e559_ & 2139095040u);
                                                if (_e560_ == 2139095040u) {
                                                    phi_975_ = true;
                                                } else {
                                                    phi_975_ = (_e560_ == 0u);
                                                }
                                                let _e564_ = phi_975_;
                                                let _e568_ = bitcast<u32>(_e351_.w);
                                                let _e569_ = (_e568_ & 2139095040u);
                                                if (_e569_ == 2139095040u) {
                                                    phi_992_ = true;
                                                } else {
                                                    phi_992_ = (_e569_ == 0u);
                                                }
                                                let _e573_ = phi_992_;
                                                let _e577_ = (_e539_ < _e125_);
                                                if _e577_ {
                                                    if _e577_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e539_] = vec4<f32>(bitcast<f32>(select(_e541_, 0u, _e546_)), bitcast<f32>(select(_e550_, 0u, _e555_)), bitcast<f32>(select(_e559_, 0u, _e564_)), bitcast<f32>(select(_e568_, 0u, _e573_)));
                                                }
                                                let _e580_ = (_e375_ + 5u);
                                                let _e582_ = bitcast<u32>(_e349_.x);
                                                let _e583_ = (_e582_ & 2139095040u);
                                                if (_e583_ == 2139095040u) {
                                                    phi_1021_ = true;
                                                } else {
                                                    phi_1021_ = (_e583_ == 0u);
                                                }
                                                let _e587_ = phi_1021_;
                                                let _e591_ = bitcast<u32>(_e349_.y);
                                                let _e592_ = (_e591_ & 2139095040u);
                                                if (_e592_ == 2139095040u) {
                                                    phi_1038_ = true;
                                                } else {
                                                    phi_1038_ = (_e592_ == 0u);
                                                }
                                                let _e596_ = phi_1038_;
                                                let _e600_ = bitcast<u32>(_e349_.z);
                                                let _e601_ = (_e600_ & 2139095040u);
                                                if (_e601_ == 2139095040u) {
                                                    phi_1055_ = true;
                                                } else {
                                                    phi_1055_ = (_e601_ == 0u);
                                                }
                                                let _e605_ = phi_1055_;
                                                let _e609_ = bitcast<u32>(_e349_.w);
                                                let _e610_ = (_e609_ & 2139095040u);
                                                if (_e610_ == 2139095040u) {
                                                    phi_1072_ = true;
                                                } else {
                                                    phi_1072_ = (_e610_ == 0u);
                                                }
                                                let _e614_ = phi_1072_;
                                                let _e618_ = (_e580_ < _e125_);
                                                if _e618_ {
                                                    if _e618_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e580_] = vec4<f32>(bitcast<f32>(select(_e582_, 0u, _e587_)), bitcast<f32>(select(_e591_, 0u, _e596_)), bitcast<f32>(select(_e600_, 0u, _e605_)), bitcast<f32>(select(_e609_, 0u, _e614_)));
                                                }
                                                let _e621_ = (_e375_ + 6u);
                                                let _e623_ = bitcast<u32>(_e347_.x);
                                                let _e624_ = (_e623_ & 2139095040u);
                                                if (_e624_ == 2139095040u) {
                                                    phi_1101_ = true;
                                                } else {
                                                    phi_1101_ = (_e624_ == 0u);
                                                }
                                                let _e628_ = phi_1101_;
                                                let _e632_ = bitcast<u32>(_e347_.y);
                                                let _e633_ = (_e632_ & 2139095040u);
                                                if (_e633_ == 2139095040u) {
                                                    phi_1118_ = true;
                                                } else {
                                                    phi_1118_ = (_e633_ == 0u);
                                                }
                                                let _e637_ = phi_1118_;
                                                let _e641_ = bitcast<u32>(_e347_.z);
                                                let _e642_ = (_e641_ & 2139095040u);
                                                if (_e642_ == 2139095040u) {
                                                    phi_1135_ = true;
                                                } else {
                                                    phi_1135_ = (_e642_ == 0u);
                                                }
                                                let _e646_ = phi_1135_;
                                                let _e650_ = bitcast<u32>(_e347_.w);
                                                let _e651_ = (_e650_ & 2139095040u);
                                                if (_e651_ == 2139095040u) {
                                                    phi_1152_ = true;
                                                } else {
                                                    phi_1152_ = (_e651_ == 0u);
                                                }
                                                let _e655_ = phi_1152_;
                                                let _e659_ = (_e621_ < _e125_);
                                                if _e659_ {
                                                    if _e659_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e621_] = vec4<f32>(bitcast<f32>(select(_e623_, 0u, _e628_)), bitcast<f32>(select(_e632_, 0u, _e637_)), bitcast<f32>(select(_e641_, 0u, _e646_)), bitcast<f32>(select(_e650_, 0u, _e655_)));
                                                }
                                                let _e662_ = (_e375_ + 7u);
                                                let _e664_ = bitcast<u32>(_e345_.x);
                                                let _e665_ = (_e664_ & 2139095040u);
                                                if (_e665_ == 2139095040u) {
                                                    phi_1181_ = true;
                                                } else {
                                                    phi_1181_ = (_e665_ == 0u);
                                                }
                                                let _e669_ = phi_1181_;
                                                let _e673_ = bitcast<u32>(_e345_.y);
                                                let _e674_ = (_e673_ & 2139095040u);
                                                if (_e674_ == 2139095040u) {
                                                    phi_1198_ = true;
                                                } else {
                                                    phi_1198_ = (_e674_ == 0u);
                                                }
                                                let _e678_ = phi_1198_;
                                                let _e682_ = bitcast<u32>(_e345_.z);
                                                let _e683_ = (_e682_ & 2139095040u);
                                                if (_e683_ == 2139095040u) {
                                                    phi_1215_ = true;
                                                } else {
                                                    phi_1215_ = (_e683_ == 0u);
                                                }
                                                let _e687_ = phi_1215_;
                                                let _e691_ = bitcast<u32>(_e345_.w);
                                                let _e692_ = (_e691_ & 2139095040u);
                                                if (_e692_ == 2139095040u) {
                                                    phi_1232_ = true;
                                                } else {
                                                    phi_1232_ = (_e692_ == 0u);
                                                }
                                                let _e696_ = phi_1232_;
                                                let _e700_ = (_e662_ < _e125_);
                                                if _e700_ {
                                                    if _e700_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e662_] = vec4<f32>(bitcast<f32>(select(_e664_, 0u, _e669_)), bitcast<f32>(select(_e673_, 0u, _e678_)), bitcast<f32>(select(_e682_, 0u, _e687_)), bitcast<f32>(select(_e691_, 0u, _e696_)));
                                                }
                                            }
                                        }
                                        workgroupBarrier();
                                        let _e705_ = (((_e151_ * _e142_) + _e364_) * select(2u, 1u, _e156_));
                                        if _e365_ {
                                            let _e706_ = (_e705_ < _e119_);
                                            if _e706_ {
                                                if _e706_ {
                                                } else {
                                                    phi_10192_ = true;
                                                    break;
                                                }
                                                let _e709_ = inputs.member[_e705_];
                                                phi_1266_ = _e709_;
                                            } else {
                                                phi_1266_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e711_ = phi_1266_;
                                            phi_1267_ = _e711_;
                                        } else {
                                            phi_1267_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e713_ = phi_1267_;
                                        if _e365_ {
                                            if _e156_ {
                                                phi_1287_ = vec4<f32>();
                                            } else {
                                                let _e714_ = (_e705_ + 1u);
                                                let _e715_ = (_e714_ < _e119_);
                                                if _e715_ {
                                                    if _e715_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    let _e718_ = inputs.member[_e714_];
                                                    phi_1286_ = _e718_;
                                                } else {
                                                    phi_1286_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e720_ = phi_1286_;
                                                phi_1287_ = _e720_;
                                            }
                                            let _e722_ = phi_1287_;
                                            phi_1288_ = _e722_;
                                        } else {
                                            phi_1288_ = vec4<f32>();
                                        }
                                        let _e724_ = phi_1288_;
                                        let _e725_ = select(true, _e156_, _e365_);
                                        let _e727_ = select(_e724_, vec4<f32>(0f, 0f, 0f, 0f), vec4(_e725_));
                                        if _e365_ {
                                            if _e160_ {
                                                let _e728_ = (_e705_ < _e121_);
                                                if _e728_ {
                                                    if _e728_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    let _e731_ = p_carrier.member[_e705_];
                                                    phi_1311_ = _e731_;
                                                } else {
                                                    phi_1311_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e733_ = phi_1311_;
                                                phi_1312_ = _e733_;
                                            } else {
                                                phi_1312_ = vec4<f32>();
                                            }
                                            let _e735_ = phi_1312_;
                                            phi_1314_ = _e735_;
                                            phi_1315_ = select(true, false, _e160_);
                                        } else {
                                            phi_1314_ = vec4<f32>();
                                            phi_1315_ = true;
                                        }
                                        let _e738_ = phi_1314_;
                                        let _e740_ = phi_1315_;
                                        let _e742_ = select(_e738_, vec4<f32>(0f, 0f, 0f, 0f), vec4(_e740_));
                                        if _e365_ {
                                            if _e160_ {
                                                if _e156_ {
                                                    phi_1342_ = vec4<f32>();
                                                } else {
                                                    let _e743_ = (_e705_ + 1u);
                                                    let _e744_ = (_e743_ < _e121_);
                                                    if _e744_ {
                                                        if _e744_ {
                                                        } else {
                                                            phi_10192_ = true;
                                                            break;
                                                        }
                                                        let _e747_ = p_carrier.member[_e743_];
                                                        phi_1341_ = _e747_;
                                                    } else {
                                                        phi_1341_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e749_ = phi_1341_;
                                                    phi_1342_ = _e749_;
                                                }
                                                let _e751_ = phi_1342_;
                                                phi_1343_ = _e751_;
                                            } else {
                                                phi_1343_ = vec4<f32>();
                                            }
                                            let _e753_ = phi_1343_;
                                            phi_1345_ = _e753_;
                                            phi_1346_ = select(true, _e156_, _e160_);
                                        } else {
                                            phi_1345_ = vec4<f32>();
                                            phi_1346_ = true;
                                        }
                                        let _e756_ = phi_1345_;
                                        let _e758_ = phi_1346_;
                                        let _e760_ = select(_e756_, vec4<f32>(0f, 0f, 0f, 0f), vec4(_e758_));
                                        phi_9345_ = _e343_;
                                        phi_1352_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1355_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1357_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1359_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1361_ = _e345_;
                                        phi_1363_ = _e347_;
                                        phi_1365_ = _e349_;
                                        phi_1367_ = _e351_;
                                        phi_1369_ = _e353_;
                                        phi_1371_ = _e355_;
                                        phi_1373_ = _e357_;
                                        phi_1375_ = _e359_;
                                        phi_1377_ = 0u;
                                        loop {
                                            let _e762_ = phi_9345_;
                                            let _e764_ = phi_1352_;
                                            let _e766_ = phi_1355_;
                                            let _e768_ = phi_1357_;
                                            let _e770_ = phi_1359_;
                                            let _e772_ = phi_1361_;
                                            let _e774_ = phi_1363_;
                                            let _e776_ = phi_1365_;
                                            let _e778_ = phi_1367_;
                                            let _e780_ = phi_1369_;
                                            let _e782_ = phi_1371_;
                                            let _e784_ = phi_1373_;
                                            let _e786_ = phi_1375_;
                                            let _e788_ = phi_1377_;
                                            local_4_ = _e770_;
                                            local_5_ = _e766_;
                                            local_6_ = _e768_;
                                            local_7_ = _e764_;
                                            local_40_ = _e772_;
                                            local_41_ = _e774_;
                                            local_42_ = _e776_;
                                            local_43_ = _e778_;
                                            local_44_ = _e780_;
                                            local_45_ = _e782_;
                                            local_46_ = _e784_;
                                            local_47_ = _e786_;
                                            let _e789_ = (_e788_ < 4u);
                                            if _e789_ {
                                                let _e790_ = (_e788_ & 3u);
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_1395_ = _e168_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1395_ = _e168_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1395_ = _e168_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1395_ = _e168_.w;
                                                        break;
                                                    }
                                                }
                                                let _e797_ = phi_1395_;
                                                let _e798_ = bitcast<u32>(_e797_);
                                                let _e799_ = (_e798_ & 2139095040u);
                                                let _e800_ = (_e799_ == 2139095040u);
                                                if _e800_ {
                                                    if ((_e798_ & 2147483647u) > 2139095040u) {
                                                        phi_1461_ = 0f;
                                                    } else {
                                                        if ((_e798_ & 2147483648u) == 0u) {
                                                            phi_1460_ = 0.999995f;
                                                        } else {
                                                            phi_1460_ = 0f;
                                                        }
                                                        let _e817_ = phi_1460_;
                                                        phi_1461_ = _e817_;
                                                    }
                                                    let _e819_ = phi_1461_;
                                                    phi_1520_ = _e819_;
                                                } else {
                                                    if (_e797_ < 0f) {
                                                        phi_1519_ = 0f;
                                                    } else {
                                                        if (_e797_ > 0.999995f) {
                                                            phi_1518_ = 0.999995f;
                                                        } else {
                                                            if _e800_ {
                                                                phi_1512_ = true;
                                                            } else {
                                                                phi_1512_ = (_e799_ == 0u);
                                                            }
                                                            let _e805_ = phi_1512_;
                                                            phi_1518_ = bitcast<f32>(select(_e798_, 0u, _e805_));
                                                        }
                                                        let _e809_ = phi_1518_;
                                                        phi_1519_ = _e809_;
                                                    }
                                                    let _e811_ = phi_1519_;
                                                    phi_1520_ = _e811_;
                                                }
                                                let _e821_ = phi_1520_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_1531_ = _e175_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1531_ = _e175_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1531_ = _e175_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1531_ = _e175_.w;
                                                        break;
                                                    }
                                                }
                                                let _e828_ = phi_1531_;
                                                let _e829_ = bitcast<u32>(_e828_);
                                                let _e830_ = (_e829_ & 2139095040u);
                                                let _e831_ = (_e830_ == 2139095040u);
                                                if _e831_ {
                                                    if ((_e829_ & 2147483647u) > 2139095040u) {
                                                        phi_1598_ = 0f;
                                                    } else {
                                                        if ((_e829_ & 2147483648u) == 0u) {
                                                            phi_1597_ = 4f;
                                                        } else {
                                                            phi_1597_ = -4f;
                                                        }
                                                        let _e848_ = phi_1597_;
                                                        phi_1598_ = _e848_;
                                                    }
                                                    let _e850_ = phi_1598_;
                                                    phi_1657_ = _e850_;
                                                } else {
                                                    if (_e828_ < -4f) {
                                                        phi_1656_ = -4f;
                                                    } else {
                                                        if (_e828_ > 4f) {
                                                            phi_1655_ = 4f;
                                                        } else {
                                                            if _e831_ {
                                                                phi_1649_ = true;
                                                            } else {
                                                                phi_1649_ = (_e830_ == 0u);
                                                            }
                                                            let _e836_ = phi_1649_;
                                                            phi_1655_ = bitcast<f32>(select(_e829_, 0u, _e836_));
                                                        }
                                                        let _e840_ = phi_1655_;
                                                        phi_1656_ = _e840_;
                                                    }
                                                    let _e842_ = phi_1656_;
                                                    phi_1657_ = _e842_;
                                                }
                                                let _e852_ = phi_1657_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_1668_ = _e182_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1668_ = _e182_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1668_ = _e182_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1668_ = _e182_.w;
                                                        break;
                                                    }
                                                }
                                                let _e859_ = phi_1668_;
                                                let _e860_ = bitcast<u32>(_e859_);
                                                let _e861_ = (_e860_ & 2139095040u);
                                                let _e862_ = (_e861_ == 2139095040u);
                                                if _e862_ {
                                                    if ((_e860_ & 2147483647u) > 2139095040u) {
                                                        phi_1734_ = 0f;
                                                    } else {
                                                        if ((_e860_ & 2147483648u) == 0u) {
                                                            phi_1733_ = 4f;
                                                        } else {
                                                            phi_1733_ = 0f;
                                                        }
                                                        let _e879_ = phi_1733_;
                                                        phi_1734_ = _e879_;
                                                    }
                                                    let _e881_ = phi_1734_;
                                                    phi_1793_ = _e881_;
                                                } else {
                                                    if (_e859_ < 0f) {
                                                        phi_1792_ = 0f;
                                                    } else {
                                                        if (_e859_ > 4f) {
                                                            phi_1791_ = 4f;
                                                        } else {
                                                            if _e862_ {
                                                                phi_1785_ = true;
                                                            } else {
                                                                phi_1785_ = (_e861_ == 0u);
                                                            }
                                                            let _e867_ = phi_1785_;
                                                            phi_1791_ = bitcast<f32>(select(_e860_, 0u, _e867_));
                                                        }
                                                        let _e871_ = phi_1791_;
                                                        phi_1792_ = _e871_;
                                                    }
                                                    let _e873_ = phi_1792_;
                                                    phi_1793_ = _e873_;
                                                }
                                                let _e883_ = phi_1793_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_1804_ = _e189_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1804_ = _e189_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1804_ = _e189_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1804_ = _e189_.w;
                                                        break;
                                                    }
                                                }
                                                let _e890_ = phi_1804_;
                                                let _e891_ = bitcast<u32>(_e890_);
                                                let _e892_ = (_e891_ & 2139095040u);
                                                let _e893_ = (_e892_ == 2139095040u);
                                                if _e893_ {
                                                    if ((_e891_ & 2147483647u) > 2139095040u) {
                                                        phi_1870_ = 0f;
                                                    } else {
                                                        if ((_e891_ & 2147483648u) == 0u) {
                                                            phi_1869_ = 1f;
                                                        } else {
                                                            phi_1869_ = 0f;
                                                        }
                                                        let _e910_ = phi_1869_;
                                                        phi_1870_ = _e910_;
                                                    }
                                                    let _e912_ = phi_1870_;
                                                    phi_1929_ = _e912_;
                                                } else {
                                                    if (_e890_ < 0f) {
                                                        phi_1928_ = 0f;
                                                    } else {
                                                        if (_e890_ > 1f) {
                                                            phi_1927_ = 1f;
                                                        } else {
                                                            if _e893_ {
                                                                phi_1921_ = true;
                                                            } else {
                                                                phi_1921_ = (_e892_ == 0u);
                                                            }
                                                            let _e898_ = phi_1921_;
                                                            phi_1927_ = bitcast<f32>(select(_e891_, 0u, _e898_));
                                                        }
                                                        let _e902_ = phi_1927_;
                                                        phi_1928_ = _e902_;
                                                    }
                                                    let _e904_ = phi_1928_;
                                                    phi_1929_ = _e904_;
                                                }
                                                let _e914_ = phi_1929_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_1940_ = _e196_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1940_ = _e196_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1940_ = _e196_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1940_ = _e196_.w;
                                                        break;
                                                    }
                                                }
                                                let _e921_ = phi_1940_;
                                                let _e922_ = bitcast<u32>(_e921_);
                                                let _e923_ = (_e922_ & 2139095040u);
                                                let _e924_ = (_e923_ == 2139095040u);
                                                if _e924_ {
                                                    if ((_e922_ & 2147483647u) > 2139095040u) {
                                                        phi_2006_ = 0f;
                                                    } else {
                                                        if ((_e922_ & 2147483648u) == 0u) {
                                                            phi_2005_ = 1000000000f;
                                                        } else {
                                                            phi_2005_ = 0f;
                                                        }
                                                        let _e941_ = phi_2005_;
                                                        phi_2006_ = _e941_;
                                                    }
                                                    let _e943_ = phi_2006_;
                                                    phi_2065_ = _e943_;
                                                } else {
                                                    if (_e921_ < 0f) {
                                                        phi_2064_ = 0f;
                                                    } else {
                                                        if (_e921_ > 1000000000f) {
                                                            phi_2063_ = 1000000000f;
                                                        } else {
                                                            if _e924_ {
                                                                phi_2057_ = true;
                                                            } else {
                                                                phi_2057_ = (_e923_ == 0u);
                                                            }
                                                            let _e929_ = phi_2057_;
                                                            phi_2063_ = bitcast<f32>(select(_e922_, 0u, _e929_));
                                                        }
                                                        let _e933_ = phi_2063_;
                                                        phi_2064_ = _e933_;
                                                    }
                                                    let _e935_ = phi_2064_;
                                                    phi_2065_ = _e935_;
                                                }
                                                let _e945_ = phi_2065_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_2076_ = _e203_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2076_ = _e203_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2076_ = _e203_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2076_ = _e203_.w;
                                                        break;
                                                    }
                                                }
                                                let _e952_ = phi_2076_;
                                                let _e953_ = bitcast<u32>(_e952_);
                                                let _e954_ = (_e953_ & 2139095040u);
                                                let _e955_ = (_e954_ == 2139095040u);
                                                if _e955_ {
                                                    if ((_e953_ & 2147483647u) > 2139095040u) {
                                                        phi_2142_ = 1f;
                                                    } else {
                                                        if ((_e953_ & 2147483648u) == 0u) {
                                                            phi_2141_ = 1000000f;
                                                        } else {
                                                            phi_2141_ = 0.000000000001f;
                                                        }
                                                        let _e972_ = phi_2141_;
                                                        phi_2142_ = _e972_;
                                                    }
                                                    let _e974_ = phi_2142_;
                                                    phi_2201_ = _e974_;
                                                } else {
                                                    if (_e952_ < 0.000000000001f) {
                                                        phi_2200_ = 0.000000000001f;
                                                    } else {
                                                        if (_e952_ > 1000000f) {
                                                            phi_2199_ = 1000000f;
                                                        } else {
                                                            if _e955_ {
                                                                phi_2193_ = true;
                                                            } else {
                                                                phi_2193_ = (_e954_ == 0u);
                                                            }
                                                            let _e960_ = phi_2193_;
                                                            phi_2199_ = bitcast<f32>(select(_e953_, 0u, _e960_));
                                                        }
                                                        let _e964_ = phi_2199_;
                                                        phi_2200_ = _e964_;
                                                    }
                                                    let _e966_ = phi_2200_;
                                                    phi_2201_ = _e966_;
                                                }
                                                let _e976_ = phi_2201_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_2212_ = _e210_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2212_ = _e210_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2212_ = _e210_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2212_ = _e210_.w;
                                                        break;
                                                    }
                                                }
                                                let _e983_ = phi_2212_;
                                                let _e984_ = bitcast<u32>(_e983_);
                                                let _e985_ = (_e984_ & 2139095040u);
                                                let _e986_ = (_e985_ == 2139095040u);
                                                if _e986_ {
                                                    if ((_e984_ & 2147483647u) > 2139095040u) {
                                                        phi_2278_ = 0f;
                                                    } else {
                                                        if ((_e984_ & 2147483648u) == 0u) {
                                                            phi_2277_ = 40f;
                                                        } else {
                                                            phi_2277_ = -40f;
                                                        }
                                                        let _e1003_ = phi_2277_;
                                                        phi_2278_ = _e1003_;
                                                    }
                                                    let _e1005_ = phi_2278_;
                                                    phi_2337_ = _e1005_;
                                                } else {
                                                    if (_e983_ < -40f) {
                                                        phi_2336_ = -40f;
                                                    } else {
                                                        if (_e983_ > 40f) {
                                                            phi_2335_ = 40f;
                                                        } else {
                                                            if _e986_ {
                                                                phi_2329_ = true;
                                                            } else {
                                                                phi_2329_ = (_e985_ == 0u);
                                                            }
                                                            let _e991_ = phi_2329_;
                                                            phi_2335_ = bitcast<f32>(select(_e984_, 0u, _e991_));
                                                        }
                                                        let _e995_ = phi_2335_;
                                                        phi_2336_ = _e995_;
                                                    }
                                                    let _e997_ = phi_2336_;
                                                    phi_2337_ = _e997_;
                                                }
                                                let _e1007_ = phi_2337_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_2348_ = _e217_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2348_ = _e217_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2348_ = _e217_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2348_ = _e217_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1014_ = phi_2348_;
                                                let _e1015_ = bitcast<u32>(_e1014_);
                                                let _e1016_ = (_e1015_ & 2139095040u);
                                                let _e1017_ = (_e1016_ == 2139095040u);
                                                if _e1017_ {
                                                    if ((_e1015_ & 2147483647u) > 2139095040u) {
                                                        phi_2414_ = 0f;
                                                    } else {
                                                        if ((_e1015_ & 2147483648u) == 0u) {
                                                            phi_2413_ = 32f;
                                                        } else {
                                                            phi_2413_ = -32f;
                                                        }
                                                        let _e1034_ = phi_2413_;
                                                        phi_2414_ = _e1034_;
                                                    }
                                                    let _e1036_ = phi_2414_;
                                                    phi_2473_ = _e1036_;
                                                } else {
                                                    if (_e1014_ < -32f) {
                                                        phi_2472_ = -32f;
                                                    } else {
                                                        if (_e1014_ > 32f) {
                                                            phi_2471_ = 32f;
                                                        } else {
                                                            if _e1017_ {
                                                                phi_2465_ = true;
                                                            } else {
                                                                phi_2465_ = (_e1016_ == 0u);
                                                            }
                                                            let _e1022_ = phi_2465_;
                                                            phi_2471_ = bitcast<f32>(select(_e1015_, 0u, _e1022_));
                                                        }
                                                        let _e1026_ = phi_2471_;
                                                        phi_2472_ = _e1026_;
                                                    }
                                                    let _e1028_ = phi_2472_;
                                                    phi_2473_ = _e1028_;
                                                }
                                                let _e1038_ = phi_2473_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_2484_ = _e224_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2484_ = _e224_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2484_ = _e224_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2484_ = _e224_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1045_ = phi_2484_;
                                                let _e1046_ = bitcast<u32>(_e1045_);
                                                let _e1047_ = (_e1046_ & 2139095040u);
                                                let _e1048_ = (_e1047_ == 2139095040u);
                                                if _e1048_ {
                                                    if ((_e1046_ & 2147483647u) > 2139095040u) {
                                                        phi_2550_ = 0f;
                                                    } else {
                                                        if ((_e1046_ & 2147483648u) == 0u) {
                                                            phi_2549_ = 4f;
                                                        } else {
                                                            phi_2549_ = -5f;
                                                        }
                                                        let _e1065_ = phi_2549_;
                                                        phi_2550_ = _e1065_;
                                                    }
                                                    let _e1067_ = phi_2550_;
                                                    phi_2609_ = _e1067_;
                                                } else {
                                                    if (_e1045_ < -5f) {
                                                        phi_2608_ = -5f;
                                                    } else {
                                                        if (_e1045_ > 4f) {
                                                            phi_2607_ = 4f;
                                                        } else {
                                                            if _e1048_ {
                                                                phi_2601_ = true;
                                                            } else {
                                                                phi_2601_ = (_e1047_ == 0u);
                                                            }
                                                            let _e1053_ = phi_2601_;
                                                            phi_2607_ = bitcast<f32>(select(_e1046_, 0u, _e1053_));
                                                        }
                                                        let _e1057_ = phi_2607_;
                                                        phi_2608_ = _e1057_;
                                                    }
                                                    let _e1059_ = phi_2608_;
                                                    phi_2609_ = _e1059_;
                                                }
                                                let _e1069_ = phi_2609_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_2620_ = _e231_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2620_ = _e231_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2620_ = _e231_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2620_ = _e231_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1076_ = phi_2620_;
                                                let _e1077_ = bitcast<u32>(_e1076_);
                                                let _e1078_ = (_e1077_ & 2139095040u);
                                                let _e1079_ = (_e1078_ == 2139095040u);
                                                if _e1079_ {
                                                    if ((_e1077_ & 2147483647u) > 2139095040u) {
                                                        phi_2687_ = 0f;
                                                    } else {
                                                        if ((_e1077_ & 2147483648u) == 0u) {
                                                            phi_2686_ = 4f;
                                                        } else {
                                                            phi_2686_ = -4f;
                                                        }
                                                        let _e1096_ = phi_2686_;
                                                        phi_2687_ = _e1096_;
                                                    }
                                                    let _e1098_ = phi_2687_;
                                                    phi_2746_ = _e1098_;
                                                } else {
                                                    if (_e1076_ < -4f) {
                                                        phi_2745_ = -4f;
                                                    } else {
                                                        if (_e1076_ > 4f) {
                                                            phi_2744_ = 4f;
                                                        } else {
                                                            if _e1079_ {
                                                                phi_2738_ = true;
                                                            } else {
                                                                phi_2738_ = (_e1078_ == 0u);
                                                            }
                                                            let _e1084_ = phi_2738_;
                                                            phi_2744_ = bitcast<f32>(select(_e1077_, 0u, _e1084_));
                                                        }
                                                        let _e1088_ = phi_2744_;
                                                        phi_2745_ = _e1088_;
                                                    }
                                                    let _e1090_ = phi_2745_;
                                                    phi_2746_ = _e1090_;
                                                }
                                                let _e1100_ = phi_2746_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_2757_ = _e238_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2757_ = _e238_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2757_ = _e238_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2757_ = _e238_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1107_ = phi_2757_;
                                                let _e1108_ = bitcast<u32>(_e1107_);
                                                let _e1109_ = (_e1108_ & 2139095040u);
                                                let _e1110_ = (_e1109_ == 2139095040u);
                                                if _e1110_ {
                                                    if ((_e1108_ & 2147483647u) > 2139095040u) {
                                                        phi_2824_ = 0f;
                                                    } else {
                                                        if ((_e1108_ & 2147483648u) == 0u) {
                                                            phi_2823_ = 16f;
                                                        } else {
                                                            phi_2823_ = -16f;
                                                        }
                                                        let _e1127_ = phi_2823_;
                                                        phi_2824_ = _e1127_;
                                                    }
                                                    let _e1129_ = phi_2824_;
                                                    phi_2883_ = _e1129_;
                                                } else {
                                                    if (_e1107_ < -16f) {
                                                        phi_2882_ = -16f;
                                                    } else {
                                                        if (_e1107_ > 16f) {
                                                            phi_2881_ = 16f;
                                                        } else {
                                                            if _e1110_ {
                                                                phi_2875_ = true;
                                                            } else {
                                                                phi_2875_ = (_e1109_ == 0u);
                                                            }
                                                            let _e1115_ = phi_2875_;
                                                            phi_2881_ = bitcast<f32>(select(_e1108_, 0u, _e1115_));
                                                        }
                                                        let _e1119_ = phi_2881_;
                                                        phi_2882_ = _e1119_;
                                                    }
                                                    let _e1121_ = phi_2882_;
                                                    phi_2883_ = _e1121_;
                                                }
                                                let _e1131_ = phi_2883_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_2894_ = _e245_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2894_ = _e245_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2894_ = _e245_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2894_ = _e245_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1138_ = phi_2894_;
                                                let _e1139_ = bitcast<u32>(_e1138_);
                                                let _e1140_ = (_e1139_ & 2139095040u);
                                                let _e1141_ = (_e1140_ == 2139095040u);
                                                if _e1141_ {
                                                    if ((_e1139_ & 2147483647u) > 2139095040u) {
                                                        phi_2960_ = 0f;
                                                    } else {
                                                        if ((_e1139_ & 2147483648u) == 0u) {
                                                            phi_2959_ = 32f;
                                                        } else {
                                                            phi_2959_ = 0f;
                                                        }
                                                        let _e1158_ = phi_2959_;
                                                        phi_2960_ = _e1158_;
                                                    }
                                                    let _e1160_ = phi_2960_;
                                                    phi_3019_ = _e1160_;
                                                } else {
                                                    if (_e1138_ < 0f) {
                                                        phi_3018_ = 0f;
                                                    } else {
                                                        if (_e1138_ > 32f) {
                                                            phi_3017_ = 32f;
                                                        } else {
                                                            if _e1141_ {
                                                                phi_3011_ = true;
                                                            } else {
                                                                phi_3011_ = (_e1140_ == 0u);
                                                            }
                                                            let _e1146_ = phi_3011_;
                                                            phi_3017_ = bitcast<f32>(select(_e1139_, 0u, _e1146_));
                                                        }
                                                        let _e1150_ = phi_3017_;
                                                        phi_3018_ = _e1150_;
                                                    }
                                                    let _e1152_ = phi_3018_;
                                                    phi_3019_ = _e1152_;
                                                }
                                                let _e1162_ = phi_3019_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_3030_ = _e252_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3030_ = _e252_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3030_ = _e252_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3030_ = _e252_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1169_ = phi_3030_;
                                                let _e1170_ = bitcast<u32>(_e1169_);
                                                let _e1171_ = (_e1170_ & 2139095040u);
                                                let _e1172_ = (_e1171_ == 2139095040u);
                                                if _e1172_ {
                                                    if ((_e1170_ & 2147483647u) > 2139095040u) {
                                                        phi_3097_ = 0f;
                                                    } else {
                                                        if ((_e1170_ & 2147483648u) == 0u) {
                                                            phi_3096_ = 1f;
                                                        } else {
                                                            phi_3096_ = -1f;
                                                        }
                                                        let _e1189_ = phi_3096_;
                                                        phi_3097_ = _e1189_;
                                                    }
                                                    let _e1191_ = phi_3097_;
                                                    phi_3156_ = _e1191_;
                                                } else {
                                                    if (_e1169_ < -1f) {
                                                        phi_3155_ = -1f;
                                                    } else {
                                                        if (_e1169_ > 1f) {
                                                            phi_3154_ = 1f;
                                                        } else {
                                                            if _e1172_ {
                                                                phi_3148_ = true;
                                                            } else {
                                                                phi_3148_ = (_e1171_ == 0u);
                                                            }
                                                            let _e1177_ = phi_3148_;
                                                            phi_3154_ = bitcast<f32>(select(_e1170_, 0u, _e1177_));
                                                        }
                                                        let _e1181_ = phi_3154_;
                                                        phi_3155_ = _e1181_;
                                                    }
                                                    let _e1183_ = phi_3155_;
                                                    phi_3156_ = _e1183_;
                                                }
                                                let _e1193_ = phi_3156_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_3167_ = _e259_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3167_ = _e259_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3167_ = _e259_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3167_ = _e259_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1200_ = phi_3167_;
                                                let _e1201_ = bitcast<u32>(_e1200_);
                                                let _e1202_ = (_e1201_ & 2139095040u);
                                                let _e1203_ = (_e1202_ == 2139095040u);
                                                if _e1203_ {
                                                    if ((_e1201_ & 2147483647u) > 2139095040u) {
                                                        phi_3233_ = 0f;
                                                    } else {
                                                        if ((_e1201_ & 2147483648u) == 0u) {
                                                            phi_3232_ = 1f;
                                                        } else {
                                                            phi_3232_ = 0f;
                                                        }
                                                        let _e1220_ = phi_3232_;
                                                        phi_3233_ = _e1220_;
                                                    }
                                                    let _e1222_ = phi_3233_;
                                                    phi_3292_ = _e1222_;
                                                } else {
                                                    if (_e1200_ < 0f) {
                                                        phi_3291_ = 0f;
                                                    } else {
                                                        if (_e1200_ > 1f) {
                                                            phi_3290_ = 1f;
                                                        } else {
                                                            if _e1203_ {
                                                                phi_3284_ = true;
                                                            } else {
                                                                phi_3284_ = (_e1202_ == 0u);
                                                            }
                                                            let _e1208_ = phi_3284_;
                                                            phi_3290_ = bitcast<f32>(select(_e1201_, 0u, _e1208_));
                                                        }
                                                        let _e1212_ = phi_3290_;
                                                        phi_3291_ = _e1212_;
                                                    }
                                                    let _e1214_ = phi_3291_;
                                                    phi_3292_ = _e1214_;
                                                }
                                                let _e1224_ = phi_3292_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_3303_ = _e266_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3303_ = _e266_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3303_ = _e266_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3303_ = _e266_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1231_ = phi_3303_;
                                                let _e1232_ = bitcast<u32>(_e1231_);
                                                let _e1233_ = (_e1232_ & 2139095040u);
                                                let _e1234_ = (_e1233_ == 2139095040u);
                                                if _e1234_ {
                                                    if ((_e1232_ & 2147483647u) > 2139095040u) {
                                                        phi_3369_ = 0f;
                                                    } else {
                                                        if ((_e1232_ & 2147483648u) == 0u) {
                                                            phi_3368_ = 1f;
                                                        } else {
                                                            phi_3368_ = 0f;
                                                        }
                                                        let _e1251_ = phi_3368_;
                                                        phi_3369_ = _e1251_;
                                                    }
                                                    let _e1253_ = phi_3369_;
                                                    phi_3428_ = _e1253_;
                                                } else {
                                                    if (_e1231_ < 0f) {
                                                        phi_3427_ = 0f;
                                                    } else {
                                                        if (_e1231_ > 1f) {
                                                            phi_3426_ = 1f;
                                                        } else {
                                                            if _e1234_ {
                                                                phi_3420_ = true;
                                                            } else {
                                                                phi_3420_ = (_e1233_ == 0u);
                                                            }
                                                            let _e1239_ = phi_3420_;
                                                            phi_3426_ = bitcast<f32>(select(_e1232_, 0u, _e1239_));
                                                        }
                                                        let _e1243_ = phi_3426_;
                                                        phi_3427_ = _e1243_;
                                                    }
                                                    let _e1245_ = phi_3427_;
                                                    phi_3428_ = _e1245_;
                                                }
                                                let _e1255_ = phi_3428_;
                                                if _e365_ {
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_3442_ = _e713_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3442_ = _e713_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3442_ = _e713_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3442_ = _e713_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1262_ = phi_3442_;
                                                    let _e1263_ = bitcast<u32>(_e1262_);
                                                    let _e1264_ = (_e1263_ & 2139095040u);
                                                    let _e1265_ = (_e1264_ == 2139095040u);
                                                    if _e1265_ {
                                                        if ((_e1263_ & 2147483647u) > 2139095040u) {
                                                            phi_3509_ = 0f;
                                                        } else {
                                                            if ((_e1263_ & 2147483648u) == 0u) {
                                                                phi_3508_ = 1000000000f;
                                                            } else {
                                                                phi_3508_ = -1000000000f;
                                                            }
                                                            let _e1282_ = phi_3508_;
                                                            phi_3509_ = _e1282_;
                                                        }
                                                        let _e1284_ = phi_3509_;
                                                        phi_3568_ = _e1284_;
                                                    } else {
                                                        if (_e1262_ < -1000000000f) {
                                                            phi_3567_ = -1000000000f;
                                                        } else {
                                                            if (_e1262_ > 1000000000f) {
                                                                phi_3566_ = 1000000000f;
                                                            } else {
                                                                if _e1265_ {
                                                                    phi_3560_ = true;
                                                                } else {
                                                                    phi_3560_ = (_e1264_ == 0u);
                                                                }
                                                                let _e1270_ = phi_3560_;
                                                                phi_3566_ = bitcast<f32>(select(_e1263_, 0u, _e1270_));
                                                            }
                                                            let _e1274_ = phi_3566_;
                                                            phi_3567_ = _e1274_;
                                                        }
                                                        let _e1276_ = phi_3567_;
                                                        phi_3568_ = _e1276_;
                                                    }
                                                    let _e1286_ = phi_3568_;
                                                    phi_3569_ = _e1286_;
                                                } else {
                                                    phi_3569_ = 0f;
                                                }
                                                let _e1288_ = phi_3569_;
                                                if _e365_ {
                                                    if _e156_ {
                                                        phi_3713_ = f32();
                                                    } else {
                                                        switch bitcast<i32>(_e790_) {
                                                            case 0: {
                                                                phi_3586_ = _e727_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_3586_ = _e727_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_3586_ = _e727_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_3586_ = _e727_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1295_ = phi_3586_;
                                                        let _e1296_ = bitcast<u32>(_e1295_);
                                                        let _e1297_ = (_e1296_ & 2139095040u);
                                                        let _e1298_ = (_e1297_ == 2139095040u);
                                                        if _e1298_ {
                                                            if ((_e1296_ & 2147483647u) > 2139095040u) {
                                                                phi_3653_ = 0f;
                                                            } else {
                                                                if ((_e1296_ & 2147483648u) == 0u) {
                                                                    phi_3652_ = 1000000000f;
                                                                } else {
                                                                    phi_3652_ = -1000000000f;
                                                                }
                                                                let _e1315_ = phi_3652_;
                                                                phi_3653_ = _e1315_;
                                                            }
                                                            let _e1317_ = phi_3653_;
                                                            phi_3712_ = _e1317_;
                                                        } else {
                                                            if (_e1295_ < -1000000000f) {
                                                                phi_3711_ = -1000000000f;
                                                            } else {
                                                                if (_e1295_ > 1000000000f) {
                                                                    phi_3710_ = 1000000000f;
                                                                } else {
                                                                    if _e1298_ {
                                                                        phi_3704_ = true;
                                                                    } else {
                                                                        phi_3704_ = (_e1297_ == 0u);
                                                                    }
                                                                    let _e1303_ = phi_3704_;
                                                                    phi_3710_ = bitcast<f32>(select(_e1296_, 0u, _e1303_));
                                                                }
                                                                let _e1307_ = phi_3710_;
                                                                phi_3711_ = _e1307_;
                                                            }
                                                            let _e1309_ = phi_3711_;
                                                            phi_3712_ = _e1309_;
                                                        }
                                                        let _e1319_ = phi_3712_;
                                                        phi_3713_ = _e1319_;
                                                    }
                                                    let _e1321_ = phi_3713_;
                                                    phi_3714_ = _e1321_;
                                                } else {
                                                    phi_3714_ = f32();
                                                }
                                                let _e1323_ = phi_3714_;
                                                let _e1324_ = select(_e1323_, 0f, _e725_);
                                                let _e1329_ = select(0f, _e1288_, (bitcast<f32>((bitcast<u32>(_e1288_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e1330_ = (_e1329_ * 499.99997f);
                                                let _e1332_ = select(_e1330_, 0f, (_e1330_ < 0f));
                                                let _e1334_ = select(_e1332_, 1f, (_e1332_ > 1f));
                                                let _e1340_ = (_e1329_ - 0.002f);
                                                if (_e1340_ != _e1340_) {
                                                    phi_8888_ = true;
                                                } else {
                                                    phi_8888_ = (0f >= _e1340_);
                                                }
                                                let _e1344_ = phi_8888_;
                                                let _e1347_ = -(_e1288_);
                                                let _e1352_ = select(0f, _e1347_, (bitcast<f32>((bitcast<u32>(_e1347_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e1353_ = (_e1352_ * 499.99997f);
                                                let _e1355_ = select(_e1353_, 0f, (_e1353_ < 0f));
                                                let _e1357_ = select(_e1355_, 1f, (_e1355_ > 1f));
                                                let _e1363_ = (_e1352_ - 0.002f);
                                                if (_e1363_ != _e1363_) {
                                                    phi_8903_ = true;
                                                } else {
                                                    phi_8903_ = (0f >= _e1363_);
                                                }
                                                let _e1367_ = phi_8903_;
                                                let _e1371_ = bitcast<u32>((((0.001f * (((_e1334_ * _e1334_) * _e1334_) * (2f - _e1334_))) + select(_e1340_, 0f, _e1344_)) + ((0.001f * (((_e1357_ * _e1357_) * _e1357_) * (2f - _e1357_))) + select(_e1363_, 0f, _e1367_))));
                                                let _e1372_ = (_e1371_ & 2139095040u);
                                                if (_e1372_ == 2139095040u) {
                                                    phi_3796_ = true;
                                                } else {
                                                    phi_3796_ = (_e1372_ == 0u);
                                                }
                                                let _e1376_ = phi_3796_;
                                                let _e1378_ = bitcast<f32>(select(_e1371_, 0u, _e1376_));
                                                if _e156_ {
                                                    phi_3901_ = 0f;
                                                    phi_3902_ = _e1378_;
                                                } else {
                                                    let _e1383_ = select(0f, _e1324_, (bitcast<f32>((bitcast<u32>(_e1324_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1384_ = (_e1383_ * 499.99997f);
                                                    let _e1386_ = select(_e1384_, 0f, (_e1384_ < 0f));
                                                    let _e1388_ = select(_e1386_, 1f, (_e1386_ > 1f));
                                                    let _e1394_ = (_e1383_ - 0.002f);
                                                    if (_e1394_ != _e1394_) {
                                                        phi_8918_ = true;
                                                    } else {
                                                        phi_8918_ = (0f >= _e1394_);
                                                    }
                                                    let _e1398_ = phi_8918_;
                                                    let _e1401_ = -(_e1324_);
                                                    let _e1406_ = select(0f, _e1401_, (bitcast<f32>((bitcast<u32>(_e1401_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1407_ = (_e1406_ * 499.99997f);
                                                    let _e1409_ = select(_e1407_, 0f, (_e1407_ < 0f));
                                                    let _e1411_ = select(_e1409_, 1f, (_e1409_ > 1f));
                                                    let _e1417_ = (_e1406_ - 0.002f);
                                                    if (_e1417_ != _e1417_) {
                                                        phi_8933_ = true;
                                                    } else {
                                                        phi_8933_ = (0f >= _e1417_);
                                                    }
                                                    let _e1421_ = phi_8933_;
                                                    let _e1425_ = bitcast<u32>((((0.001f * (((_e1388_ * _e1388_) * _e1388_) * (2f - _e1388_))) + select(_e1394_, 0f, _e1398_)) + ((0.001f * (((_e1411_ * _e1411_) * _e1411_) * (2f - _e1411_))) + select(_e1417_, 0f, _e1421_))));
                                                    let _e1426_ = (_e1425_ & 2139095040u);
                                                    if (_e1426_ == 2139095040u) {
                                                        phi_3881_ = true;
                                                    } else {
                                                        phi_3881_ = (_e1426_ == 0u);
                                                    }
                                                    let _e1430_ = phi_3881_;
                                                    let _e1432_ = bitcast<f32>(select(_e1425_, 0u, _e1430_));
                                                    let _e1434_ = (0.5f * (_e1378_ + _e1432_));
                                                    if (_e914_ >= 1f) {
                                                        phi_3899_ = _e1434_;
                                                        phi_3900_ = _e1434_;
                                                    } else {
                                                        phi_3899_ = (_e1432_ + (_e914_ * (_e1434_ - _e1432_)));
                                                        phi_3900_ = (_e1378_ + (_e914_ * (_e1434_ - _e1378_)));
                                                    }
                                                    let _e1443_ = phi_3899_;
                                                    let _e1445_ = phi_3900_;
                                                    phi_3901_ = _e1443_;
                                                    phi_3902_ = _e1445_;
                                                }
                                                let _e1447_ = phi_3901_;
                                                let _e1449_ = phi_3902_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_3913_ = _e742_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3913_ = _e742_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3913_ = _e742_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3913_ = _e742_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1456_ = phi_3913_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_3924_ = _e786_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3924_ = _e786_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3924_ = _e786_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3924_ = _e786_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1463_ = phi_3924_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_3935_ = _e782_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3935_ = _e782_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3935_ = _e782_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3935_ = _e782_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1470_ = phi_3935_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_3946_ = _e778_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3946_ = _e778_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3946_ = _e778_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3946_ = _e778_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1477_ = phi_3946_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_3957_ = _e774_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3957_ = _e774_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3957_ = _e774_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3957_ = _e774_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1484_ = phi_3957_;
                                                let _e1485_ = (1f - _e821_);
                                                if _e365_ {
                                                    phi_3968_ = type_20_(_e821_, (_e1485_ * ((_e852_ * _e1288_) + (_e883_ * _e1449_))));
                                                } else {
                                                    phi_3968_ = type_20_(1f, 0f);
                                                }
                                                let _e1492_ = phi_3968_;
                                                let _e1495_ = (_e131_ & 255u);
                                                let _e1496_ = (_e1495_ < 512u);
                                                if _e1496_ {
                                                } else {
                                                    phi_9951_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e1495_] = _e1492_.member;
                                                let _e1498_ = (256u + _e1495_);
                                                let _e1499_ = (_e1498_ < 512u);
                                                if _e1499_ {
                                                } else {
                                                    phi_9951_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e1498_] = _e1492_.member_1_;
                                                workgroupBarrier();
                                                phi_3987_ = 1u;
                                                phi_3990_ = _e1492_;
                                                loop {
                                                    let _e1502_ = phi_3987_;
                                                    let _e1504_ = phi_3990_;
                                                    local = _e1504_;
                                                    local_1_ = _e1504_;
                                                    let _e1505_ = (_e1502_ < 256u);
                                                    if _e1505_ {
                                                        if (_e1495_ >= _e1502_) {
                                                            let _e1508_ = ((_e1495_ - _e1502_) & 255u);
                                                            if (_e1508_ < 512u) {
                                                            } else {
                                                                phi_9238_ = true;
                                                                break;
                                                            }
                                                            let _e1511_ = scan_scratch[_e1508_];
                                                            let _e1512_ = (256u + _e1508_);
                                                            if (_e1512_ < 512u) {
                                                            } else {
                                                                phi_9238_ = true;
                                                                break;
                                                            }
                                                            let _e1515_ = scan_scratch[_e1512_];
                                                            phi_4028_ = type_20_((_e1504_.member * _e1511_), ((_e1504_.member * _e1515_) + _e1504_.member_1_));
                                                        } else {
                                                            phi_4028_ = _e1504_;
                                                        }
                                                        let _e1523_ = phi_4028_;
                                                        workgroupBarrier();
                                                        if _e1496_ {
                                                        } else {
                                                            phi_9238_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1495_] = _e1523_.member;
                                                        if _e1499_ {
                                                        } else {
                                                            phi_9238_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1498_] = _e1523_.member_1_;
                                                        workgroupBarrier();
                                                        phi_3988_ = (_e1502_ << bitcast<u32>(1i));
                                                        phi_3991_ = _e1523_;
                                                    } else {
                                                        phi_3988_ = u32();
                                                        phi_3991_ = type_20_();
                                                    }
                                                    let _e1529_ = phi_3988_;
                                                    let _e1531_ = phi_3991_;
                                                    phi_3987_ = _e1529_;
                                                    phi_3990_ = _e1531_;
                                                    phi_9238_ = _e762_;
                                                    if !(_e1505_) {
                                                        break;
                                                    }
                                                }
                                                let _e1534_ = phi_9238_;
                                                phi_9951_ = _e1534_;
                                                if _e1534_ {
                                                    break;
                                                }
                                                let _e1536_ = local;
                                                let _e1539_ = local_1_;
                                                let _e1543_ = bitcast<u32>(((_e1536_.member * _e1463_) + _e1539_.member_1_));
                                                let _e1544_ = (_e1543_ & 2139095040u);
                                                if (_e1544_ == 2139095040u) {
                                                    phi_4062_ = true;
                                                } else {
                                                    phi_4062_ = (_e1544_ == 0u);
                                                }
                                                let _e1548_ = phi_4062_;
                                                let _e1550_ = bitcast<f32>(select(_e1543_, 0u, _e1548_));
                                                let _e1551_ = (_e371_ > 0u);
                                                if _e1551_ {
                                                    if (_e371_ <= 256u) {
                                                        phi_4077_ = (_e371_ - 1u);
                                                    } else {
                                                        phi_4077_ = 255u;
                                                    }
                                                    let _e1555_ = phi_4077_;
                                                    if (_e1555_ < 512u) {
                                                    } else {
                                                        phi_9951_ = true;
                                                        break;
                                                    }
                                                    let _e1558_ = scan_scratch[_e1555_];
                                                    let _e1559_ = (256u + _e1555_);
                                                    if (_e1559_ < 512u) {
                                                    } else {
                                                        phi_9951_ = true;
                                                        break;
                                                    }
                                                    let _e1562_ = scan_scratch[_e1559_];
                                                    let _e1565_ = bitcast<u32>(((_e1558_ * _e1463_) + _e1562_));
                                                    let _e1566_ = (_e1565_ & 2139095040u);
                                                    if (_e1566_ == 2139095040u) {
                                                        phi_4105_ = true;
                                                    } else {
                                                        phi_4105_ = (_e1566_ == 0u);
                                                    }
                                                    let _e1570_ = phi_4105_;
                                                    phi_4111_ = bitcast<f32>(select(_e1565_, 0u, _e1570_));
                                                } else {
                                                    phi_4111_ = _e1463_;
                                                }
                                                let _e1574_ = phi_4111_;
                                                workgroupBarrier();
                                                let _e1575_ = bitcast<u32>(_e1550_);
                                                let _e1576_ = (_e1575_ & 2139095040u);
                                                let _e1577_ = (_e1576_ == 2139095040u);
                                                if _e1577_ {
                                                    if ((_e1575_ & 2147483647u) > 2139095040u) {
                                                        phi_4178_ = 0f;
                                                    } else {
                                                        if ((_e1575_ & 2147483648u) == 0u) {
                                                            phi_4177_ = 1000000000f;
                                                        } else {
                                                            phi_4177_ = -1000000000f;
                                                        }
                                                        let _e1594_ = phi_4177_;
                                                        phi_4178_ = _e1594_;
                                                    }
                                                    let _e1596_ = phi_4178_;
                                                    phi_4237_ = _e1596_;
                                                } else {
                                                    if (_e1550_ < -1000000000f) {
                                                        phi_4236_ = -1000000000f;
                                                    } else {
                                                        if (_e1550_ > 1000000000f) {
                                                            phi_4235_ = 1000000000f;
                                                        } else {
                                                            if _e1577_ {
                                                                phi_4229_ = true;
                                                            } else {
                                                                phi_4229_ = (_e1576_ == 0u);
                                                            }
                                                            let _e1582_ = phi_4229_;
                                                            phi_4235_ = bitcast<f32>(select(_e1575_, 0u, _e1582_));
                                                        }
                                                        let _e1586_ = phi_4235_;
                                                        phi_4236_ = _e1586_;
                                                    }
                                                    let _e1588_ = phi_4236_;
                                                    phi_4237_ = _e1588_;
                                                }
                                                let _e1598_ = phi_4237_;
                                                let _e1599_ = bitcast<u32>(_e1574_);
                                                let _e1600_ = (_e1599_ & 2139095040u);
                                                let _e1601_ = (_e1600_ == 2139095040u);
                                                if _e1601_ {
                                                    if ((_e1599_ & 2147483647u) > 2139095040u) {
                                                        phi_4304_ = 0f;
                                                    } else {
                                                        if ((_e1599_ & 2147483648u) == 0u) {
                                                            phi_4303_ = 1000000000f;
                                                        } else {
                                                            phi_4303_ = -1000000000f;
                                                        }
                                                        let _e1618_ = phi_4303_;
                                                        phi_4304_ = _e1618_;
                                                    }
                                                    let _e1620_ = phi_4304_;
                                                    phi_4363_ = _e1620_;
                                                } else {
                                                    if (_e1574_ < -1000000000f) {
                                                        phi_4362_ = -1000000000f;
                                                    } else {
                                                        if (_e1574_ > 1000000000f) {
                                                            phi_4361_ = 1000000000f;
                                                        } else {
                                                            if _e1601_ {
                                                                phi_4355_ = true;
                                                            } else {
                                                                phi_4355_ = (_e1600_ == 0u);
                                                            }
                                                            let _e1606_ = phi_4355_;
                                                            phi_4361_ = bitcast<f32>(select(_e1599_, 0u, _e1606_));
                                                        }
                                                        let _e1610_ = phi_4361_;
                                                        phi_4362_ = _e1610_;
                                                    }
                                                    let _e1612_ = phi_4362_;
                                                    phi_4363_ = _e1612_;
                                                }
                                                let _e1622_ = phi_4363_;
                                                if _e365_ {
                                                    let _e1623_ = bitcast<u32>(_e1456_);
                                                    let _e1624_ = (_e1623_ & 2139095040u);
                                                    let _e1625_ = (_e1624_ == 2139095040u);
                                                    if _e1625_ {
                                                        if ((_e1623_ & 2147483647u) > 2139095040u) {
                                                            phi_4433_ = 0f;
                                                        } else {
                                                            if ((_e1623_ & 2147483648u) == 0u) {
                                                                phi_4432_ = 64f;
                                                            } else {
                                                                phi_4432_ = -64f;
                                                            }
                                                            let _e1642_ = phi_4432_;
                                                            phi_4433_ = _e1642_;
                                                        }
                                                        let _e1644_ = phi_4433_;
                                                        phi_4492_ = _e1644_;
                                                    } else {
                                                        if (_e1456_ < -64f) {
                                                            phi_4491_ = -64f;
                                                        } else {
                                                            if (_e1456_ > 64f) {
                                                                phi_4490_ = 64f;
                                                            } else {
                                                                if _e1625_ {
                                                                    phi_4484_ = true;
                                                                } else {
                                                                    phi_4484_ = (_e1624_ == 0u);
                                                                }
                                                                let _e1630_ = phi_4484_;
                                                                phi_4490_ = bitcast<f32>(select(_e1623_, 0u, _e1630_));
                                                            }
                                                            let _e1634_ = phi_4490_;
                                                            phi_4491_ = _e1634_;
                                                        }
                                                        let _e1636_ = phi_4491_;
                                                        phi_4492_ = _e1636_;
                                                    }
                                                    let _e1646_ = phi_4492_;
                                                    let _e1647_ = bitcast<u32>(_e1598_);
                                                    let _e1648_ = (_e1647_ & 2139095040u);
                                                    let _e1649_ = (_e1648_ == 2139095040u);
                                                    if _e1649_ {
                                                        if ((_e1647_ & 2147483647u) > 2139095040u) {
                                                            phi_4558_ = 0f;
                                                        } else {
                                                            if ((_e1647_ & 2147483648u) == 0u) {
                                                                phi_4557_ = 1000000000f;
                                                            } else {
                                                                phi_4557_ = 0f;
                                                            }
                                                            let _e1666_ = phi_4557_;
                                                            phi_4558_ = _e1666_;
                                                        }
                                                        let _e1668_ = phi_4558_;
                                                        phi_4617_ = _e1668_;
                                                    } else {
                                                        if (_e1598_ < 0f) {
                                                            phi_4616_ = 0f;
                                                        } else {
                                                            if (_e1598_ > 1000000000f) {
                                                                phi_4615_ = 1000000000f;
                                                            } else {
                                                                if _e1649_ {
                                                                    phi_4609_ = true;
                                                                } else {
                                                                    phi_4609_ = (_e1648_ == 0u);
                                                                }
                                                                let _e1654_ = phi_4609_;
                                                                phi_4615_ = bitcast<f32>(select(_e1647_, 0u, _e1654_));
                                                            }
                                                            let _e1658_ = phi_4615_;
                                                            phi_4616_ = _e1658_;
                                                        }
                                                        let _e1660_ = phi_4616_;
                                                        phi_4617_ = _e1660_;
                                                    }
                                                    let _e1670_ = phi_4617_;
                                                    let _e1671_ = (_e1670_ - _e945_);
                                                    let _e1674_ = (select(0f, _e1671_, (_e1671_ > 0f)) + _e976_);
                                                    let _e1675_ = bitcast<u32>(_e1674_);
                                                    if ((_e1675_ & 2147483647u) > 2139095040u) {
                                                        phi_4678_ = f32();
                                                        phi_4679_ = true;
                                                    } else {
                                                        let _e1678_ = (_e1674_ <= 0f);
                                                        if _e1678_ {
                                                            phi_4677_ = f32();
                                                        } else {
                                                            let _e1679_ = (_e1675_ & 2139095040u);
                                                            if (_e1679_ != 2139095040u) {
                                                                let _e1681_ = (_e1679_ == 0u);
                                                                if _e1681_ {
                                                                    phi_4655_ = bitcast<u32>((_e1674_ * 16777216f));
                                                                } else {
                                                                    phi_4655_ = _e1675_;
                                                                }
                                                                let _e1685_ = phi_4655_;
                                                                let _e1695_ = bitcast<f32>(((_e1685_ & 8388607u) | 1065353216u));
                                                                let _e1696_ = (_e1695_ - 1f);
                                                                phi_4676_ = ((f32(((bitcast<i32>(((_e1685_ >> bitcast<u32>(23u)) & 255u)) - 127i) + select(0i, -24i, _e1681_))) + _e1696_) + ((_e1696_ * (2f - _e1695_)) * (0.4407808f + (_e1696_ * (-0.24266946f + (_e1696_ * 0.08161574f))))));
                                                            } else {
                                                                phi_4676_ = 128f;
                                                            }
                                                            let _e1708_ = phi_4676_;
                                                            phi_4677_ = _e1708_;
                                                        }
                                                        let _e1710_ = phi_4677_;
                                                        phi_4678_ = _e1710_;
                                                        phi_4679_ = _e1678_;
                                                    }
                                                    let _e1712_ = phi_4678_;
                                                    let _e1714_ = phi_4679_;
                                                    let _e1716_ = (select(_e1712_, -126f, _e1714_) - _e1007_);
                                                    let _e1720_ = (_e1069_ - (_e1038_ * select(0f, _e1716_, (_e1716_ > 0f))));
                                                    let _e1721_ = bitcast<u32>(_e1720_);
                                                    let _e1722_ = (_e1721_ & 2139095040u);
                                                    let _e1723_ = (_e1722_ == 2139095040u);
                                                    if _e1723_ {
                                                        if ((_e1721_ & 2147483647u) > 2139095040u) {
                                                            phi_4757_ = 0f;
                                                        } else {
                                                            if ((_e1721_ & 2147483648u) == 0u) {
                                                                phi_4756_ = 4f;
                                                            } else {
                                                                phi_4756_ = -5f;
                                                            }
                                                            let _e1740_ = phi_4756_;
                                                            phi_4757_ = _e1740_;
                                                        }
                                                        let _e1742_ = phi_4757_;
                                                        phi_4816_ = _e1742_;
                                                    } else {
                                                        if (_e1720_ < -5f) {
                                                            phi_4815_ = -5f;
                                                        } else {
                                                            if (_e1720_ > 4f) {
                                                                phi_4814_ = 4f;
                                                            } else {
                                                                if _e1723_ {
                                                                    phi_4808_ = true;
                                                                } else {
                                                                    phi_4808_ = (_e1722_ == 0u);
                                                                }
                                                                let _e1728_ = phi_4808_;
                                                                phi_4814_ = bitcast<f32>(select(_e1721_, 0u, _e1728_));
                                                            }
                                                            let _e1732_ = phi_4814_;
                                                            phi_4815_ = _e1732_;
                                                        }
                                                        let _e1734_ = phi_4815_;
                                                        phi_4816_ = _e1734_;
                                                    }
                                                    let _e1744_ = phi_4816_;
                                                    let _e1746_ = select(-5f, _e1744_, (_e1744_ >= -5f));
                                                    let _e1748_ = select(5f, _e1746_, (_e1746_ <= 5f));
                                                    let _e1750_ = (_e1748_ - _e1748_);
                                                    let _e1772_ = ((((bitcast<f32>(((bitcast<u32>((_e1748_ + 12582912f)) + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1750_)) * _e1750_)) * _e1750_)) * _e1750_)) * _e1750_))) * (1f + (_e1100_ * _e1646_))) * _e1288_) + (_e1131_ * _e1598_));
                                                    let _e1773_ = bitcast<u32>(_e1772_);
                                                    let _e1774_ = (_e1773_ & 2139095040u);
                                                    let _e1775_ = (_e1774_ == 2139095040u);
                                                    if _e1775_ {
                                                        if ((_e1773_ & 2147483647u) > 2139095040u) {
                                                            phi_4917_ = 0f;
                                                        } else {
                                                            if ((_e1773_ & 2147483648u) == 0u) {
                                                                phi_4916_ = 1000000000f;
                                                            } else {
                                                                phi_4916_ = -1000000000f;
                                                            }
                                                            let _e1792_ = phi_4916_;
                                                            phi_4917_ = _e1792_;
                                                        }
                                                        let _e1794_ = phi_4917_;
                                                        phi_4976_ = _e1794_;
                                                    } else {
                                                        if (_e1772_ < -1000000000f) {
                                                            phi_4975_ = -1000000000f;
                                                        } else {
                                                            if (_e1772_ > 1000000000f) {
                                                                phi_4974_ = 1000000000f;
                                                            } else {
                                                                if _e1775_ {
                                                                    phi_4968_ = true;
                                                                } else {
                                                                    phi_4968_ = (_e1774_ == 0u);
                                                                }
                                                                let _e1780_ = phi_4968_;
                                                                phi_4974_ = bitcast<f32>(select(_e1773_, 0u, _e1780_));
                                                            }
                                                            let _e1784_ = phi_4974_;
                                                            phi_4975_ = _e1784_;
                                                        }
                                                        let _e1786_ = phi_4975_;
                                                        phi_4976_ = _e1786_;
                                                    }
                                                    let _e1796_ = phi_4976_;
                                                    phi_4977_ = _e1796_;
                                                } else {
                                                    phi_4977_ = 0f;
                                                }
                                                let _e1798_ = phi_4977_;
                                                let _e1799_ = bitcast<u32>(_e1798_);
                                                let _e1800_ = (_e1799_ & 2139095040u);
                                                let _e1801_ = (_e1800_ == 2139095040u);
                                                if _e1801_ {
                                                    if ((_e1799_ & 2147483647u) > 2139095040u) {
                                                        phi_5044_ = 0f;
                                                    } else {
                                                        if ((_e1799_ & 2147483648u) == 0u) {
                                                            phi_5043_ = 1000000f;
                                                        } else {
                                                            phi_5043_ = -1000000f;
                                                        }
                                                        let _e1818_ = phi_5043_;
                                                        phi_5044_ = _e1818_;
                                                    }
                                                    let _e1820_ = phi_5044_;
                                                    phi_5103_ = _e1820_;
                                                } else {
                                                    if (_e1798_ < -1000000f) {
                                                        phi_5102_ = -1000000f;
                                                    } else {
                                                        if (_e1798_ > 1000000f) {
                                                            phi_5101_ = 1000000f;
                                                        } else {
                                                            if _e1801_ {
                                                                phi_5095_ = true;
                                                            } else {
                                                                phi_5095_ = (_e1800_ == 0u);
                                                            }
                                                            let _e1806_ = phi_5095_;
                                                            phi_5101_ = bitcast<f32>(select(_e1799_, 0u, _e1806_));
                                                        }
                                                        let _e1810_ = phi_5101_;
                                                        phi_5102_ = _e1810_;
                                                    }
                                                    let _e1812_ = phi_5102_;
                                                    phi_5103_ = _e1812_;
                                                }
                                                let _e1822_ = phi_5103_;
                                                let _e1823_ = (_e1822_ * _e1162_);
                                                let _e1828_ = select(0f, _e1823_, (bitcast<f32>((bitcast<u32>(_e1823_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e1830_ = select(_e1828_, -4096f, (_e1828_ < -4096f));
                                                let _e1832_ = select(_e1830_, 4096f, (_e1830_ > 4096f));
                                                let _e1833_ = (_e371_ == 0u);
                                                if _e1833_ {
                                                    phi_5139_ = 0u;
                                                } else {
                                                    if (_e371_ <= 256u) {
                                                        phi_5138_ = (_e371_ - 1u);
                                                    } else {
                                                        phi_5138_ = 255u;
                                                    }
                                                    let _e1837_ = phi_5138_;
                                                    phi_5139_ = _e1837_;
                                                }
                                                let _e1839_ = phi_5139_;
                                                let _e1840_ = (_e131_ < 512u);
                                                if _e1840_ {
                                                } else {
                                                    phi_9951_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e131_] = _e1822_;
                                                let _e1842_ = (256u + _e131_);
                                                let _e1843_ = (_e1842_ < 512u);
                                                if _e1843_ {
                                                } else {
                                                    phi_9951_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e1842_] = _e1832_;
                                                let _e1845_ = (_e131_ == 0u);
                                                if _e1845_ {
                                                    let _e1846_ = bitcast<u32>(_e1477_);
                                                    let _e1847_ = (_e1846_ & 2139095040u);
                                                    let _e1848_ = (_e1847_ == 2139095040u);
                                                    if _e1848_ {
                                                        if ((_e1846_ & 2147483647u) > 2139095040u) {
                                                            phi_5223_ = 0f;
                                                        } else {
                                                            if ((_e1846_ & 2147483648u) == 0u) {
                                                                phi_5222_ = 1000000f;
                                                            } else {
                                                                phi_5222_ = -1000000f;
                                                            }
                                                            let _e1865_ = phi_5222_;
                                                            phi_5223_ = _e1865_;
                                                        }
                                                        let _e1867_ = phi_5223_;
                                                        phi_5282_ = _e1867_;
                                                    } else {
                                                        if (_e1477_ < -1000000f) {
                                                            phi_5281_ = -1000000f;
                                                        } else {
                                                            if (_e1477_ > 1000000f) {
                                                                phi_5280_ = 1000000f;
                                                            } else {
                                                                if _e1848_ {
                                                                    phi_5274_ = true;
                                                                } else {
                                                                    phi_5274_ = (_e1847_ == 0u);
                                                                }
                                                                let _e1853_ = phi_5274_;
                                                                phi_5280_ = bitcast<f32>(select(_e1846_, 0u, _e1853_));
                                                            }
                                                            let _e1857_ = phi_5280_;
                                                            phi_5281_ = _e1857_;
                                                        }
                                                        let _e1859_ = phi_5281_;
                                                        phi_5282_ = _e1859_;
                                                    }
                                                    let _e1869_ = phi_5282_;
                                                    halo[0] = _e1869_;
                                                    let _e1875_ = select(0f, _e1470_, (bitcast<f32>((bitcast<u32>(_e1470_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1877_ = select(_e1875_, -4096f, (_e1875_ < -4096f));
                                                    halo[1] = select(_e1877_, 4096f, (_e1877_ > 4096f));
                                                }
                                                workgroupBarrier();
                                                if _e1845_ {
                                                    let _e1887_ = halo[0];
                                                    phi_5324_ = _e1887_;
                                                } else {
                                                    let _e1882_ = ((_e131_ - 1u) & 255u);
                                                    if (_e1882_ < 512u) {
                                                    } else {
                                                        phi_9951_ = true;
                                                        break;
                                                    }
                                                    let _e1885_ = scan_scratch[_e1882_];
                                                    phi_5324_ = _e1885_;
                                                }
                                                let _e1889_ = phi_5324_;
                                                if _e1845_ {
                                                    let _e1897_ = halo[1];
                                                    phi_5341_ = _e1897_;
                                                } else {
                                                    let _e1892_ = (256u + ((_e131_ - 1u) & 255u));
                                                    if (_e1892_ < 512u) {
                                                    } else {
                                                        phi_9951_ = true;
                                                        break;
                                                    }
                                                    let _e1895_ = scan_scratch[_e1892_];
                                                    phi_5341_ = _e1895_;
                                                }
                                                let _e1899_ = phi_5341_;
                                                if _e1551_ {
                                                    if (_e1839_ < 512u) {
                                                    } else {
                                                        phi_9951_ = true;
                                                        break;
                                                    }
                                                    let _e1904_ = scan_scratch[_e1839_];
                                                    phi_5355_ = _e1904_;
                                                } else {
                                                    let _e1901_ = halo[0];
                                                    phi_5355_ = _e1901_;
                                                }
                                                let _e1906_ = phi_5355_;
                                                if _e1551_ {
                                                    let _e1909_ = (256u + _e1839_);
                                                    if (_e1909_ < 512u) {
                                                    } else {
                                                        phi_9951_ = true;
                                                        break;
                                                    }
                                                    let _e1912_ = scan_scratch[_e1909_];
                                                    phi_5370_ = _e1912_;
                                                } else {
                                                    let _e1908_ = halo[1];
                                                    phi_5370_ = _e1908_;
                                                }
                                                let _e1914_ = phi_5370_;
                                                workgroupBarrier();
                                                if _e365_ {
                                                    let _e1919_ = select(0f, _e1899_, (bitcast<f32>((bitcast<u32>(_e1899_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1921_ = select(_e1919_, -4096f, (_e1919_ < -4096f));
                                                    let _e1923_ = select(_e1921_, 4096f, (_e1921_ > 4096f));
                                                    let _e1928_ = select(0f, _e1832_, (bitcast<f32>((bitcast<u32>(_e1832_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1930_ = select(_e1928_, -4096f, (_e1928_ < -4096f));
                                                    let _e1932_ = select(_e1930_, 4096f, (_e1930_ > 4096f));
                                                    let _e1933_ = (_e1932_ * _e1932_);
                                                    let _e1934_ = (_e1923_ * _e1923_);
                                                    let _e1935_ = (1f + _e1933_);
                                                    let _e1936_ = (1f + _e1934_);
                                                    if (_e1935_ != _e1935_) {
                                                        phi_8948_ = true;
                                                    } else {
                                                        phi_8948_ = (0.000000000001f >= _e1935_);
                                                    }
                                                    let _e1940_ = phi_8948_;
                                                    let _e1941_ = select(_e1935_, 0.000000000001f, _e1940_);
                                                    let _e1942_ = (0.5f * _e1941_);
                                                    let _e1947_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e1941_) >> bitcast<u32>(1i))));
                                                    let _e1951_ = (_e1947_ * (1.5f - (_e1942_ * (_e1947_ * _e1947_))));
                                                    let _e1955_ = (_e1951_ * (1.5f - (_e1942_ * (_e1951_ * _e1951_))));
                                                    let _e1959_ = (_e1955_ * (1.5f - (_e1942_ * (_e1955_ * _e1955_))));
                                                    if (_e1936_ != _e1936_) {
                                                        phi_8963_ = true;
                                                    } else {
                                                        phi_8963_ = (0.000000000001f >= _e1936_);
                                                    }
                                                    let _e1963_ = phi_8963_;
                                                    let _e1964_ = select(_e1936_, 0.000000000001f, _e1963_);
                                                    let _e1965_ = (0.5f * _e1964_);
                                                    let _e1970_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e1964_) >> bitcast<u32>(1i))));
                                                    let _e1974_ = (_e1970_ * (1.5f - (_e1965_ * (_e1970_ * _e1970_))));
                                                    let _e1978_ = (_e1974_ * (1.5f - (_e1965_ * (_e1974_ * _e1974_))));
                                                    let _e1982_ = (_e1978_ * (1.5f - (_e1965_ * (_e1978_ * _e1978_))));
                                                    let _e1983_ = (_e1935_ * _e1959_);
                                                    let _e1984_ = (_e1936_ * _e1982_);
                                                    let _e1985_ = (_e1983_ + 1f);
                                                    let _e1988_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1985_)));
                                                    let _e1992_ = (_e1988_ + (_e1988_ * (1f - (_e1985_ * _e1988_))));
                                                    let _e1996_ = (_e1992_ + (_e1992_ * (1f - (_e1985_ * _e1992_))));
                                                    let _e2001_ = (_e1933_ * (_e1996_ + (_e1996_ * (1f - (_e1985_ * _e1996_)))));
                                                    let _e2002_ = (_e1984_ + 1f);
                                                    let _e2005_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2002_)));
                                                    let _e2009_ = (_e2005_ + (_e2005_ * (1f - (_e2002_ * _e2005_))));
                                                    let _e2013_ = (_e2009_ + (_e2009_ * (1f - (_e2002_ * _e2009_))));
                                                    let _e2018_ = (_e1934_ * (_e2013_ + (_e2013_ * (1f - (_e2002_ * _e2013_)))));
                                                    let _e2019_ = (_e1983_ + _e1984_);
                                                    let _e2022_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2019_)));
                                                    let _e2026_ = (_e2022_ + (_e2022_ * (1f - (_e2019_ * _e2022_))));
                                                    let _e2030_ = (_e2026_ + (_e2026_ * (1f - (_e2019_ * _e2026_))));
                                                    let _e2034_ = (_e2030_ + (_e2030_ * (1f - (_e2019_ * _e2030_))));
                                                    let _e2040_ = (((_e1932_ + _e1923_) * _e2034_) * (1f + (0.5f * (_e1959_ * _e1982_))));
                                                    let _e2041_ = (_e2001_ + _e2018_);
                                                    let _e2052_ = ((((((_e2041_ * (2f + _e2041_)) + ((_e2001_ * _e2018_) * (1f + _e2041_))) + (_e1932_ * _e1923_)) * _e2034_) * _e1959_) * _e1982_);
                                                    let _e2055_ = bitcast<f32>((bitcast<u32>(_e1923_) & 2147483647u));
                                                    let _e2058_ = bitcast<f32>((bitcast<u32>(_e1932_) & 2147483647u));
                                                    let _e2059_ = (_e2055_ != _e2055_);
                                                    if _e2059_ {
                                                        phi_8978_ = true;
                                                    } else {
                                                        phi_8978_ = (_e2058_ >= _e2055_);
                                                    }
                                                    let _e2062_ = phi_8978_;
                                                    if (select(_e2055_, _e2058_, _e2062_) <= 0f) {
                                                        phi_5576_ = 0f;
                                                        phi_5577_ = 0f;
                                                    } else {
                                                        let _e2066_ = select(_e2040_, -1f, (_e2040_ < -1f));
                                                        let _e2070_ = select(_e2052_, 0f, (_e2052_ < 0f));
                                                        phi_5576_ = select(_e2070_, 1f, (_e2070_ > 1f));
                                                        phi_5577_ = select(_e2066_, 1f, (_e2066_ > 1f));
                                                    }
                                                    let _e2074_ = phi_5576_;
                                                    let _e2076_ = phi_5577_;
                                                    if (_e1224_ > 0f) {
                                                        if _e2059_ {
                                                            phi_8993_ = true;
                                                        } else {
                                                            phi_8993_ = (_e2058_ >= _e2055_);
                                                        }
                                                        let _e2080_ = phi_8993_;
                                                        let _e2081_ = select(_e2055_, _e2058_, _e2080_);
                                                        if (_e2081_ <= 0f) {
                                                            phi_5810_ = type_21_(0f, 0f, 0f);
                                                            phi_5811_ = type_21_();
                                                            phi_5812_ = true;
                                                        } else {
                                                            let _e2083_ = (_e1923_ != _e1923_);
                                                            if _e2083_ {
                                                                phi_9008_ = true;
                                                            } else {
                                                                phi_9008_ = (_e1932_ <= _e1923_);
                                                            }
                                                            let _e2086_ = phi_9008_;
                                                            let _e2087_ = select(_e1923_, _e1932_, _e2086_);
                                                            if _e2083_ {
                                                                phi_9023_ = true;
                                                            } else {
                                                                phi_9023_ = (_e1932_ >= _e1923_);
                                                            }
                                                            let _e2090_ = phi_9023_;
                                                            let _e2091_ = select(_e1923_, _e1932_, _e2090_);
                                                            let _e2093_ = select(_e2087_, -1f, (_e2087_ < -1f));
                                                            let _e2095_ = select(_e2093_, 1f, (_e2093_ > 1f));
                                                            let _e2097_ = select(_e2091_, -1f, (_e2091_ < -1f));
                                                            let _e2099_ = select(_e2097_, 1f, (_e2097_ > 1f));
                                                            let _e2100_ = (_e2099_ - _e2095_);
                                                            if (_e2100_ != _e2100_) {
                                                                phi_9038_ = true;
                                                            } else {
                                                                phi_9038_ = (0f >= _e2100_);
                                                            }
                                                            let _e2104_ = phi_9038_;
                                                            let _e2105_ = select(_e2100_, 0f, _e2104_);
                                                            let _e2106_ = (_e2099_ + _e2095_);
                                                            let _e2107_ = (0.5f * _e2106_);
                                                            let _e2108_ = (0.5f * _e2100_);
                                                            let _e2109_ = (_e2107_ * _e2107_);
                                                            let _e2110_ = (_e2108_ * _e2108_);
                                                            let _e2112_ = (1f - (_e2109_ + _e2110_));
                                                            let _e2116_ = ((_e2112_ * _e2112_) + ((4f * _e2109_) * _e2110_));
                                                            let _e2117_ = (_e2107_ * _e2112_);
                                                            let _e2118_ = (_e2117_ * _e2116_);
                                                            if (_e2081_ <= 1f) {
                                                                let _e2190_ = (2f * _e2109_);
                                                                let _e2196_ = (((_e2112_ - _e2190_) * _e2116_) + (_e2117_ * ((_e2106_ * 2f) * ((2f * _e2110_) - _e2112_))));
                                                                let _e2204_ = (select(-1f, 1f, (_e1932_ >= _e1923_)) * (_e2107_ * (((_e2100_ * -1f) * _e2116_) + (_e2112_ * ((_e2100_ * 2f) * (_e2190_ - _e2112_))))));
                                                                let _e2209_ = bitcast<u32>(_e2118_);
                                                                let _e2210_ = (_e2209_ & 2139095040u);
                                                                if (_e2210_ == 2139095040u) {
                                                                    phi_5732_ = true;
                                                                } else {
                                                                    phi_5732_ = (_e2210_ == 0u);
                                                                }
                                                                let _e2214_ = phi_5732_;
                                                                phi_5804_ = type_21_(bitcast<f32>(select(_e2209_, 0u, _e2214_)), (0.5f * (_e2196_ - _e2204_)), (0.5f * (_e2196_ + _e2204_)));
                                                                phi_5805_ = type_21_();
                                                                phi_5806_ = true;
                                                            } else {
                                                                let _e2120_ = (_e2091_ - _e2087_);
                                                                if (_e2105_ <= 0f) {
                                                                    phi_5797_ = type_21_();
                                                                    phi_5798_ = true;
                                                                } else {
                                                                    let _e2122_ = (_e2120_ <= 0.000001f);
                                                                    if _e2122_ {
                                                                        phi_5796_ = type_21_();
                                                                    } else {
                                                                        if (_e2120_ != _e2120_) {
                                                                            phi_9053_ = true;
                                                                        } else {
                                                                            phi_9053_ = (0.000001f >= _e2120_);
                                                                        }
                                                                        let _e2126_ = phi_9053_;
                                                                        let _e2127_ = select(_e2120_, 0.000001f, _e2126_);
                                                                        let _e2130_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2127_)));
                                                                        let _e2134_ = (_e2130_ + (_e2130_ * (1f - (_e2127_ * _e2130_))));
                                                                        let _e2138_ = (_e2134_ + (_e2134_ * (1f - (_e2127_ * _e2134_))));
                                                                        let _e2142_ = (_e2138_ + (_e2138_ * (1f - (_e2127_ * _e2138_))));
                                                                        let _e2144_ = (_e2118_ * (_e2105_ * _e2142_));
                                                                        if ((_e1932_ - _e1923_) >= 0f) {
                                                                            phi_5772_ = _e2142_;
                                                                        } else {
                                                                            phi_5772_ = -(_e2142_);
                                                                        }
                                                                        let _e2149_ = phi_5772_;
                                                                        if (_e2058_ >= 1f) {
                                                                            phi_9072_ = 0f;
                                                                        } else {
                                                                            let _e2151_ = (1f - _e1933_);
                                                                            phi_9072_ = (((_e1932_ * _e2151_) * _e2151_) * _e2151_);
                                                                        }
                                                                        let _e2156_ = phi_9072_;
                                                                        if (_e2055_ >= 1f) {
                                                                            phi_9087_ = 0f;
                                                                        } else {
                                                                            let _e2160_ = (1f - _e1934_);
                                                                            phi_9087_ = (((_e1923_ * _e2160_) * _e2160_) * _e2160_);
                                                                        }
                                                                        let _e2165_ = phi_9087_;
                                                                        let _e2168_ = bitcast<u32>(_e2144_);
                                                                        let _e2169_ = (_e2168_ & 2139095040u);
                                                                        if (_e2169_ == 2139095040u) {
                                                                            phi_5789_ = true;
                                                                        } else {
                                                                            phi_5789_ = (_e2169_ == 0u);
                                                                        }
                                                                        let _e2173_ = phi_5789_;
                                                                        phi_5796_ = type_21_(bitcast<f32>(select(_e2168_, 0u, _e2173_)), ((_e2144_ - _e2165_) * _e2149_), ((_e2156_ - _e2144_) * _e2149_));
                                                                    }
                                                                    let _e2178_ = phi_5796_;
                                                                    phi_5797_ = _e2178_;
                                                                    phi_5798_ = _e2122_;
                                                                }
                                                                let _e2180_ = phi_5797_;
                                                                let _e2182_ = phi_5798_;
                                                                if _e2182_ {
                                                                    phi_5803_ = type_21_(0f, 0f, 0f);
                                                                } else {
                                                                    phi_5803_ = type_21_();
                                                                }
                                                                let _e2184_ = phi_5803_;
                                                                phi_5804_ = _e2184_;
                                                                phi_5805_ = _e2180_;
                                                                phi_5806_ = _e2182_;
                                                            }
                                                            let _e2219_ = phi_5804_;
                                                            let _e2221_ = phi_5805_;
                                                            let _e2223_ = phi_5806_;
                                                            phi_5810_ = _e2219_;
                                                            phi_5811_ = _e2221_;
                                                            phi_5812_ = _e2223_;
                                                        }
                                                        let _e2225_ = phi_5810_;
                                                        let _e2227_ = phi_5811_;
                                                        let _e2229_ = phi_5812_;
                                                        if _e2229_ {
                                                            phi_5816_ = _e2225_;
                                                        } else {
                                                            phi_5816_ = _e2227_;
                                                        }
                                                        let _e2231_ = phi_5816_;
                                                        phi_5822_ = (((1f - _e1224_) * _e2076_) + (_e1224_ * _e2231_.member));
                                                    } else {
                                                        phi_5822_ = _e2076_;
                                                    }
                                                    let _e2238_ = phi_5822_;
                                                    let _e2241_ = bitcast<u32>((_e2238_ + (_e1193_ * _e2074_)));
                                                    let _e2242_ = (_e2241_ & 2139095040u);
                                                    if (_e2242_ == 2139095040u) {
                                                        phi_5835_ = true;
                                                    } else {
                                                        phi_5835_ = (_e2242_ == 0u);
                                                    }
                                                    let _e2246_ = phi_5835_;
                                                    phi_5841_ = bitcast<f32>(select(_e2241_, 0u, _e2246_));
                                                } else {
                                                    phi_5841_ = 0f;
                                                }
                                                let _e2250_ = phi_5841_;
                                                if _e158_ {
                                                    if _e1840_ {
                                                    } else {
                                                        phi_9951_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e131_] = _e2250_;
                                                    if _e1845_ {
                                                        let _e2268_ = bitcast<u32>(_e1484_);
                                                        let _e2269_ = (_e2268_ & 2139095040u);
                                                        if (_e2269_ == 2139095040u) {
                                                            phi_5865_ = true;
                                                        } else {
                                                            phi_5865_ = (_e2269_ == 0u);
                                                        }
                                                        let _e2273_ = phi_5865_;
                                                        halo[2] = bitcast<f32>(select(_e2268_, 0u, _e2273_));
                                                    }
                                                    workgroupBarrier();
                                                    if _e1845_ {
                                                        let _e2283_ = halo[2];
                                                        phi_5887_ = _e2283_;
                                                    } else {
                                                        let _e2278_ = ((_e131_ - 1u) & 255u);
                                                        if (_e2278_ < 512u) {
                                                        } else {
                                                            phi_9951_ = true;
                                                            break;
                                                        }
                                                        let _e2281_ = scan_scratch[_e2278_];
                                                        phi_5887_ = _e2281_;
                                                    }
                                                    let _e2285_ = phi_5887_;
                                                    if _e1551_ {
                                                        if (_e1839_ < 512u) {
                                                        } else {
                                                            phi_9951_ = true;
                                                            break;
                                                        }
                                                        let _e2290_ = scan_scratch[_e1839_];
                                                        phi_5901_ = _e2290_;
                                                    } else {
                                                        let _e2287_ = halo[2];
                                                        phi_5901_ = _e2287_;
                                                    }
                                                    let _e2292_ = phi_5901_;
                                                    workgroupBarrier();
                                                    if _e365_ {
                                                        let _e2299_ = bitcast<u32>((((1f - _e1255_) * (0.5f * (_e2250_ + _e2285_))) + (_e1255_ * _e1889_)));
                                                        let _e2300_ = (_e2299_ & 2139095040u);
                                                        if (_e2300_ == 2139095040u) {
                                                            phi_5921_ = true;
                                                        } else {
                                                            phi_5921_ = (_e2300_ == 0u);
                                                        }
                                                        let _e2304_ = phi_5921_;
                                                        phi_5927_ = bitcast<f32>(select(_e2299_, 0u, _e2304_));
                                                    } else {
                                                        phi_5927_ = 0f;
                                                    }
                                                    let _e2308_ = phi_5927_;
                                                    phi_5956_ = type_22_(_e2308_, _e1598_, _e1622_, _e1914_, _e1906_, _e2292_);
                                                } else {
                                                    if _e365_ {
                                                        let _e2257_ = bitcast<u32>((((1f - _e1255_) * _e2250_) + (_e1255_ * (0.5f * (_e1822_ + _e1889_)))));
                                                        let _e2258_ = (_e2257_ & 2139095040u);
                                                        if (_e2258_ == 2139095040u) {
                                                            phi_5948_ = true;
                                                        } else {
                                                            phi_5948_ = (_e2258_ == 0u);
                                                        }
                                                        let _e2262_ = phi_5948_;
                                                        phi_5954_ = bitcast<f32>(select(_e2257_, 0u, _e2262_));
                                                    } else {
                                                        phi_5954_ = 0f;
                                                    }
                                                    let _e2266_ = phi_5954_;
                                                    phi_5956_ = type_22_(_e2266_, _e1598_, _e1622_, _e1914_, _e1906_, 0f);
                                                }
                                                let _e2311_ = phi_5956_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_5973_ = vec4<f32>(_e2311_.member, _e770_.y, _e770_.z, _e770_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_5973_ = vec4<f32>(_e770_.x, _e2311_.member, _e770_.z, _e770_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_5973_ = vec4<f32>(_e770_.x, _e770_.y, _e2311_.member, _e770_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_5973_ = vec4<f32>(_e770_.x, _e770_.y, _e770_.z, _e2311_.member);
                                                        break;
                                                    }
                                                }
                                                let _e2340_ = phi_5973_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_5984_ = vec4<f32>(_e2311_.member_1_, _e766_.y, _e766_.z, _e766_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_5984_ = vec4<f32>(_e766_.x, _e2311_.member_1_, _e766_.z, _e766_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_5984_ = vec4<f32>(_e766_.x, _e766_.y, _e2311_.member_1_, _e766_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_5984_ = vec4<f32>(_e766_.x, _e766_.y, _e766_.z, _e2311_.member_1_);
                                                        break;
                                                    }
                                                }
                                                let _e2363_ = phi_5984_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_5995_ = vec4<f32>(_e2311_.member_2_, _e786_.y, _e786_.z, _e786_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_5995_ = vec4<f32>(_e786_.x, _e2311_.member_2_, _e786_.z, _e786_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_5995_ = vec4<f32>(_e786_.x, _e786_.y, _e2311_.member_2_, _e786_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_5995_ = vec4<f32>(_e786_.x, _e786_.y, _e786_.z, _e2311_.member_2_);
                                                        break;
                                                    }
                                                }
                                                let _e2386_ = phi_5995_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_6006_ = vec4<f32>(_e2311_.member_3_, _e782_.y, _e782_.z, _e782_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6006_ = vec4<f32>(_e782_.x, _e2311_.member_3_, _e782_.z, _e782_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6006_ = vec4<f32>(_e782_.x, _e782_.y, _e2311_.member_3_, _e782_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6006_ = vec4<f32>(_e782_.x, _e782_.y, _e782_.z, _e2311_.member_3_);
                                                        break;
                                                    }
                                                }
                                                let _e2409_ = phi_6006_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_6017_ = vec4<f32>(_e2311_.member_4_, _e778_.y, _e778_.z, _e778_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6017_ = vec4<f32>(_e778_.x, _e2311_.member_4_, _e778_.z, _e778_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6017_ = vec4<f32>(_e778_.x, _e778_.y, _e2311_.member_4_, _e778_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6017_ = vec4<f32>(_e778_.x, _e778_.y, _e778_.z, _e2311_.member_4_);
                                                        break;
                                                    }
                                                }
                                                let _e2432_ = phi_6017_;
                                                switch bitcast<i32>(_e790_) {
                                                    case 0: {
                                                        phi_6028_ = vec4<f32>(_e2311_.member_5_, _e774_.y, _e774_.z, _e774_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6028_ = vec4<f32>(_e774_.x, _e2311_.member_5_, _e774_.z, _e774_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6028_ = vec4<f32>(_e774_.x, _e774_.y, _e2311_.member_5_, _e774_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6028_ = vec4<f32>(_e774_.x, _e774_.y, _e774_.z, _e2311_.member_5_);
                                                        break;
                                                    }
                                                }
                                                let _e2455_ = phi_6028_;
                                                if _e156_ {
                                                    phi_9953_ = _e1534_;
                                                    phi_8158_ = _e764_;
                                                    phi_8159_ = _e768_;
                                                    phi_8160_ = _e772_;
                                                    phi_8161_ = _e776_;
                                                    phi_8162_ = _e780_;
                                                    phi_8163_ = _e784_;
                                                } else {
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_6042_ = _e760_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6042_ = _e760_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6042_ = _e760_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6042_ = _e760_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2462_ = phi_6042_;
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_6053_ = _e784_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6053_ = _e784_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6053_ = _e784_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6053_ = _e784_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2469_ = phi_6053_;
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_6064_ = _e780_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6064_ = _e780_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6064_ = _e780_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6064_ = _e780_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2476_ = phi_6064_;
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_6075_ = _e776_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6075_ = _e776_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6075_ = _e776_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6075_ = _e776_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2483_ = phi_6075_;
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_6086_ = _e772_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6086_ = _e772_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6086_ = _e772_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6086_ = _e772_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2490_ = phi_6086_;
                                                    if _e365_ {
                                                        phi_6097_ = type_20_(_e821_, (_e1485_ * ((_e852_ * _e1324_) + (_e883_ * _e1447_))));
                                                    } else {
                                                        phi_6097_ = type_20_(1f, 0f);
                                                    }
                                                    let _e2497_ = phi_6097_;
                                                    if _e1496_ {
                                                    } else {
                                                        phi_9951_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e1495_] = _e2497_.member;
                                                    if _e1499_ {
                                                    } else {
                                                        phi_9951_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e1498_] = _e2497_.member_1_;
                                                    workgroupBarrier();
                                                    phi_6116_ = 1u;
                                                    phi_6119_ = _e2497_;
                                                    loop {
                                                        let _e2501_ = phi_6116_;
                                                        let _e2503_ = phi_6119_;
                                                        local_2_ = _e2503_;
                                                        local_3_ = _e2503_;
                                                        let _e2504_ = (_e2501_ < 256u);
                                                        if _e2504_ {
                                                            if (_e1495_ >= _e2501_) {
                                                                let _e2507_ = ((_e1495_ - _e2501_) & 255u);
                                                                if (_e2507_ < 512u) {
                                                                } else {
                                                                    phi_9703_ = true;
                                                                    break;
                                                                }
                                                                let _e2510_ = scan_scratch[_e2507_];
                                                                let _e2511_ = (256u + _e2507_);
                                                                if (_e2511_ < 512u) {
                                                                } else {
                                                                    phi_9703_ = true;
                                                                    break;
                                                                }
                                                                let _e2514_ = scan_scratch[_e2511_];
                                                                phi_6157_ = type_20_((_e2503_.member * _e2510_), ((_e2503_.member * _e2514_) + _e2503_.member_1_));
                                                            } else {
                                                                phi_6157_ = _e2503_;
                                                            }
                                                            let _e2522_ = phi_6157_;
                                                            workgroupBarrier();
                                                            if _e1496_ {
                                                            } else {
                                                                phi_9703_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1495_] = _e2522_.member;
                                                            if _e1499_ {
                                                            } else {
                                                                phi_9703_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1498_] = _e2522_.member_1_;
                                                            workgroupBarrier();
                                                            phi_6117_ = (_e2501_ << bitcast<u32>(1i));
                                                            phi_6120_ = _e2522_;
                                                        } else {
                                                            phi_6117_ = u32();
                                                            phi_6120_ = type_20_();
                                                        }
                                                        let _e2528_ = phi_6117_;
                                                        let _e2530_ = phi_6120_;
                                                        phi_6116_ = _e2528_;
                                                        phi_6119_ = _e2530_;
                                                        phi_9703_ = _e1534_;
                                                        if !(_e2504_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2533_ = phi_9703_;
                                                    phi_9951_ = _e2533_;
                                                    if _e2533_ {
                                                        break;
                                                    }
                                                    let _e2535_ = local_2_;
                                                    let _e2538_ = local_3_;
                                                    let _e2542_ = bitcast<u32>(((_e2535_.member * _e2469_) + _e2538_.member_1_));
                                                    let _e2543_ = (_e2542_ & 2139095040u);
                                                    if (_e2543_ == 2139095040u) {
                                                        phi_6191_ = true;
                                                    } else {
                                                        phi_6191_ = (_e2543_ == 0u);
                                                    }
                                                    let _e2547_ = phi_6191_;
                                                    let _e2549_ = bitcast<f32>(select(_e2542_, 0u, _e2547_));
                                                    if _e1551_ {
                                                        if (_e371_ <= 256u) {
                                                            phi_6206_ = (_e371_ - 1u);
                                                        } else {
                                                            phi_6206_ = 255u;
                                                        }
                                                        let _e2553_ = phi_6206_;
                                                        if (_e2553_ < 512u) {
                                                        } else {
                                                            phi_9951_ = true;
                                                            break;
                                                        }
                                                        let _e2556_ = scan_scratch[_e2553_];
                                                        let _e2557_ = (256u + _e2553_);
                                                        if (_e2557_ < 512u) {
                                                        } else {
                                                            phi_9951_ = true;
                                                            break;
                                                        }
                                                        let _e2560_ = scan_scratch[_e2557_];
                                                        let _e2563_ = bitcast<u32>(((_e2556_ * _e2469_) + _e2560_));
                                                        let _e2564_ = (_e2563_ & 2139095040u);
                                                        if (_e2564_ == 2139095040u) {
                                                            phi_6234_ = true;
                                                        } else {
                                                            phi_6234_ = (_e2564_ == 0u);
                                                        }
                                                        let _e2568_ = phi_6234_;
                                                        phi_6240_ = bitcast<f32>(select(_e2563_, 0u, _e2568_));
                                                    } else {
                                                        phi_6240_ = _e2469_;
                                                    }
                                                    let _e2572_ = phi_6240_;
                                                    workgroupBarrier();
                                                    let _e2573_ = bitcast<u32>(_e2549_);
                                                    let _e2574_ = (_e2573_ & 2139095040u);
                                                    let _e2575_ = (_e2574_ == 2139095040u);
                                                    if _e2575_ {
                                                        if ((_e2573_ & 2147483647u) > 2139095040u) {
                                                            phi_6307_ = 0f;
                                                        } else {
                                                            if ((_e2573_ & 2147483648u) == 0u) {
                                                                phi_6306_ = 1000000000f;
                                                            } else {
                                                                phi_6306_ = -1000000000f;
                                                            }
                                                            let _e2592_ = phi_6306_;
                                                            phi_6307_ = _e2592_;
                                                        }
                                                        let _e2594_ = phi_6307_;
                                                        phi_6366_ = _e2594_;
                                                    } else {
                                                        if (_e2549_ < -1000000000f) {
                                                            phi_6365_ = -1000000000f;
                                                        } else {
                                                            if (_e2549_ > 1000000000f) {
                                                                phi_6364_ = 1000000000f;
                                                            } else {
                                                                if _e2575_ {
                                                                    phi_6358_ = true;
                                                                } else {
                                                                    phi_6358_ = (_e2574_ == 0u);
                                                                }
                                                                let _e2580_ = phi_6358_;
                                                                phi_6364_ = bitcast<f32>(select(_e2573_, 0u, _e2580_));
                                                            }
                                                            let _e2584_ = phi_6364_;
                                                            phi_6365_ = _e2584_;
                                                        }
                                                        let _e2586_ = phi_6365_;
                                                        phi_6366_ = _e2586_;
                                                    }
                                                    let _e2596_ = phi_6366_;
                                                    let _e2597_ = bitcast<u32>(_e2572_);
                                                    let _e2598_ = (_e2597_ & 2139095040u);
                                                    let _e2599_ = (_e2598_ == 2139095040u);
                                                    if _e2599_ {
                                                        if ((_e2597_ & 2147483647u) > 2139095040u) {
                                                            phi_6433_ = 0f;
                                                        } else {
                                                            if ((_e2597_ & 2147483648u) == 0u) {
                                                                phi_6432_ = 1000000000f;
                                                            } else {
                                                                phi_6432_ = -1000000000f;
                                                            }
                                                            let _e2616_ = phi_6432_;
                                                            phi_6433_ = _e2616_;
                                                        }
                                                        let _e2618_ = phi_6433_;
                                                        phi_6492_ = _e2618_;
                                                    } else {
                                                        if (_e2572_ < -1000000000f) {
                                                            phi_6491_ = -1000000000f;
                                                        } else {
                                                            if (_e2572_ > 1000000000f) {
                                                                phi_6490_ = 1000000000f;
                                                            } else {
                                                                if _e2599_ {
                                                                    phi_6484_ = true;
                                                                } else {
                                                                    phi_6484_ = (_e2598_ == 0u);
                                                                }
                                                                let _e2604_ = phi_6484_;
                                                                phi_6490_ = bitcast<f32>(select(_e2597_, 0u, _e2604_));
                                                            }
                                                            let _e2608_ = phi_6490_;
                                                            phi_6491_ = _e2608_;
                                                        }
                                                        let _e2610_ = phi_6491_;
                                                        phi_6492_ = _e2610_;
                                                    }
                                                    let _e2620_ = phi_6492_;
                                                    if _e365_ {
                                                        let _e2621_ = bitcast<u32>(_e2462_);
                                                        let _e2622_ = (_e2621_ & 2139095040u);
                                                        let _e2623_ = (_e2622_ == 2139095040u);
                                                        if _e2623_ {
                                                            if ((_e2621_ & 2147483647u) > 2139095040u) {
                                                                phi_6562_ = 0f;
                                                            } else {
                                                                if ((_e2621_ & 2147483648u) == 0u) {
                                                                    phi_6561_ = 64f;
                                                                } else {
                                                                    phi_6561_ = -64f;
                                                                }
                                                                let _e2640_ = phi_6561_;
                                                                phi_6562_ = _e2640_;
                                                            }
                                                            let _e2642_ = phi_6562_;
                                                            phi_6621_ = _e2642_;
                                                        } else {
                                                            if (_e2462_ < -64f) {
                                                                phi_6620_ = -64f;
                                                            } else {
                                                                if (_e2462_ > 64f) {
                                                                    phi_6619_ = 64f;
                                                                } else {
                                                                    if _e2623_ {
                                                                        phi_6613_ = true;
                                                                    } else {
                                                                        phi_6613_ = (_e2622_ == 0u);
                                                                    }
                                                                    let _e2628_ = phi_6613_;
                                                                    phi_6619_ = bitcast<f32>(select(_e2621_, 0u, _e2628_));
                                                                }
                                                                let _e2632_ = phi_6619_;
                                                                phi_6620_ = _e2632_;
                                                            }
                                                            let _e2634_ = phi_6620_;
                                                            phi_6621_ = _e2634_;
                                                        }
                                                        let _e2644_ = phi_6621_;
                                                        let _e2645_ = bitcast<u32>(_e2596_);
                                                        let _e2646_ = (_e2645_ & 2139095040u);
                                                        let _e2647_ = (_e2646_ == 2139095040u);
                                                        if _e2647_ {
                                                            if ((_e2645_ & 2147483647u) > 2139095040u) {
                                                                phi_6687_ = 0f;
                                                            } else {
                                                                if ((_e2645_ & 2147483648u) == 0u) {
                                                                    phi_6686_ = 1000000000f;
                                                                } else {
                                                                    phi_6686_ = 0f;
                                                                }
                                                                let _e2664_ = phi_6686_;
                                                                phi_6687_ = _e2664_;
                                                            }
                                                            let _e2666_ = phi_6687_;
                                                            phi_6746_ = _e2666_;
                                                        } else {
                                                            if (_e2596_ < 0f) {
                                                                phi_6745_ = 0f;
                                                            } else {
                                                                if (_e2596_ > 1000000000f) {
                                                                    phi_6744_ = 1000000000f;
                                                                } else {
                                                                    if _e2647_ {
                                                                        phi_6738_ = true;
                                                                    } else {
                                                                        phi_6738_ = (_e2646_ == 0u);
                                                                    }
                                                                    let _e2652_ = phi_6738_;
                                                                    phi_6744_ = bitcast<f32>(select(_e2645_, 0u, _e2652_));
                                                                }
                                                                let _e2656_ = phi_6744_;
                                                                phi_6745_ = _e2656_;
                                                            }
                                                            let _e2658_ = phi_6745_;
                                                            phi_6746_ = _e2658_;
                                                        }
                                                        let _e2668_ = phi_6746_;
                                                        let _e2669_ = (_e2668_ - _e945_);
                                                        let _e2672_ = (select(0f, _e2669_, (_e2669_ > 0f)) + _e976_);
                                                        let _e2673_ = bitcast<u32>(_e2672_);
                                                        if ((_e2673_ & 2147483647u) > 2139095040u) {
                                                            phi_6807_ = f32();
                                                            phi_6808_ = true;
                                                        } else {
                                                            let _e2676_ = (_e2672_ <= 0f);
                                                            if _e2676_ {
                                                                phi_6806_ = f32();
                                                            } else {
                                                                let _e2677_ = (_e2673_ & 2139095040u);
                                                                if (_e2677_ != 2139095040u) {
                                                                    let _e2679_ = (_e2677_ == 0u);
                                                                    if _e2679_ {
                                                                        phi_6784_ = bitcast<u32>((_e2672_ * 16777216f));
                                                                    } else {
                                                                        phi_6784_ = _e2673_;
                                                                    }
                                                                    let _e2683_ = phi_6784_;
                                                                    let _e2693_ = bitcast<f32>(((_e2683_ & 8388607u) | 1065353216u));
                                                                    let _e2694_ = (_e2693_ - 1f);
                                                                    phi_6805_ = ((f32(((bitcast<i32>(((_e2683_ >> bitcast<u32>(23u)) & 255u)) - 127i) + select(0i, -24i, _e2679_))) + _e2694_) + ((_e2694_ * (2f - _e2693_)) * (0.4407808f + (_e2694_ * (-0.24266946f + (_e2694_ * 0.08161574f))))));
                                                                } else {
                                                                    phi_6805_ = 128f;
                                                                }
                                                                let _e2706_ = phi_6805_;
                                                                phi_6806_ = _e2706_;
                                                            }
                                                            let _e2708_ = phi_6806_;
                                                            phi_6807_ = _e2708_;
                                                            phi_6808_ = _e2676_;
                                                        }
                                                        let _e2710_ = phi_6807_;
                                                        let _e2712_ = phi_6808_;
                                                        let _e2714_ = (select(_e2710_, -126f, _e2712_) - _e1007_);
                                                        let _e2718_ = (_e1069_ - (_e1038_ * select(0f, _e2714_, (_e2714_ > 0f))));
                                                        let _e2719_ = bitcast<u32>(_e2718_);
                                                        let _e2720_ = (_e2719_ & 2139095040u);
                                                        let _e2721_ = (_e2720_ == 2139095040u);
                                                        if _e2721_ {
                                                            if ((_e2719_ & 2147483647u) > 2139095040u) {
                                                                phi_6886_ = 0f;
                                                            } else {
                                                                if ((_e2719_ & 2147483648u) == 0u) {
                                                                    phi_6885_ = 4f;
                                                                } else {
                                                                    phi_6885_ = -5f;
                                                                }
                                                                let _e2738_ = phi_6885_;
                                                                phi_6886_ = _e2738_;
                                                            }
                                                            let _e2740_ = phi_6886_;
                                                            phi_6945_ = _e2740_;
                                                        } else {
                                                            if (_e2718_ < -5f) {
                                                                phi_6944_ = -5f;
                                                            } else {
                                                                if (_e2718_ > 4f) {
                                                                    phi_6943_ = 4f;
                                                                } else {
                                                                    if _e2721_ {
                                                                        phi_6937_ = true;
                                                                    } else {
                                                                        phi_6937_ = (_e2720_ == 0u);
                                                                    }
                                                                    let _e2726_ = phi_6937_;
                                                                    phi_6943_ = bitcast<f32>(select(_e2719_, 0u, _e2726_));
                                                                }
                                                                let _e2730_ = phi_6943_;
                                                                phi_6944_ = _e2730_;
                                                            }
                                                            let _e2732_ = phi_6944_;
                                                            phi_6945_ = _e2732_;
                                                        }
                                                        let _e2742_ = phi_6945_;
                                                        let _e2744_ = select(-5f, _e2742_, (_e2742_ >= -5f));
                                                        let _e2746_ = select(5f, _e2744_, (_e2744_ <= 5f));
                                                        let _e2748_ = (_e2746_ - _e2746_);
                                                        let _e2770_ = ((((bitcast<f32>(((bitcast<u32>((_e2746_ + 12582912f)) + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e2748_)) * _e2748_)) * _e2748_)) * _e2748_)) * _e2748_))) * (1f + (_e1100_ * _e2644_))) * _e1324_) + (_e1131_ * _e2596_));
                                                        let _e2771_ = bitcast<u32>(_e2770_);
                                                        let _e2772_ = (_e2771_ & 2139095040u);
                                                        let _e2773_ = (_e2772_ == 2139095040u);
                                                        if _e2773_ {
                                                            if ((_e2771_ & 2147483647u) > 2139095040u) {
                                                                phi_7046_ = 0f;
                                                            } else {
                                                                if ((_e2771_ & 2147483648u) == 0u) {
                                                                    phi_7045_ = 1000000000f;
                                                                } else {
                                                                    phi_7045_ = -1000000000f;
                                                                }
                                                                let _e2790_ = phi_7045_;
                                                                phi_7046_ = _e2790_;
                                                            }
                                                            let _e2792_ = phi_7046_;
                                                            phi_7105_ = _e2792_;
                                                        } else {
                                                            if (_e2770_ < -1000000000f) {
                                                                phi_7104_ = -1000000000f;
                                                            } else {
                                                                if (_e2770_ > 1000000000f) {
                                                                    phi_7103_ = 1000000000f;
                                                                } else {
                                                                    if _e2773_ {
                                                                        phi_7097_ = true;
                                                                    } else {
                                                                        phi_7097_ = (_e2772_ == 0u);
                                                                    }
                                                                    let _e2778_ = phi_7097_;
                                                                    phi_7103_ = bitcast<f32>(select(_e2771_, 0u, _e2778_));
                                                                }
                                                                let _e2782_ = phi_7103_;
                                                                phi_7104_ = _e2782_;
                                                            }
                                                            let _e2784_ = phi_7104_;
                                                            phi_7105_ = _e2784_;
                                                        }
                                                        let _e2794_ = phi_7105_;
                                                        phi_7106_ = _e2794_;
                                                    } else {
                                                        phi_7106_ = 0f;
                                                    }
                                                    let _e2796_ = phi_7106_;
                                                    let _e2797_ = bitcast<u32>(_e2796_);
                                                    let _e2798_ = (_e2797_ & 2139095040u);
                                                    let _e2799_ = (_e2798_ == 2139095040u);
                                                    if _e2799_ {
                                                        if ((_e2797_ & 2147483647u) > 2139095040u) {
                                                            phi_7173_ = 0f;
                                                        } else {
                                                            if ((_e2797_ & 2147483648u) == 0u) {
                                                                phi_7172_ = 1000000f;
                                                            } else {
                                                                phi_7172_ = -1000000f;
                                                            }
                                                            let _e2816_ = phi_7172_;
                                                            phi_7173_ = _e2816_;
                                                        }
                                                        let _e2818_ = phi_7173_;
                                                        phi_7232_ = _e2818_;
                                                    } else {
                                                        if (_e2796_ < -1000000f) {
                                                            phi_7231_ = -1000000f;
                                                        } else {
                                                            if (_e2796_ > 1000000f) {
                                                                phi_7230_ = 1000000f;
                                                            } else {
                                                                if _e2799_ {
                                                                    phi_7224_ = true;
                                                                } else {
                                                                    phi_7224_ = (_e2798_ == 0u);
                                                                }
                                                                let _e2804_ = phi_7224_;
                                                                phi_7230_ = bitcast<f32>(select(_e2797_, 0u, _e2804_));
                                                            }
                                                            let _e2808_ = phi_7230_;
                                                            phi_7231_ = _e2808_;
                                                        }
                                                        let _e2810_ = phi_7231_;
                                                        phi_7232_ = _e2810_;
                                                    }
                                                    let _e2820_ = phi_7232_;
                                                    let _e2821_ = (_e2820_ * _e1162_);
                                                    let _e2826_ = select(0f, _e2821_, (bitcast<f32>((bitcast<u32>(_e2821_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e2828_ = select(_e2826_, -4096f, (_e2826_ < -4096f));
                                                    let _e2830_ = select(_e2828_, 4096f, (_e2828_ > 4096f));
                                                    if _e1833_ {
                                                        phi_7268_ = 0u;
                                                    } else {
                                                        if (_e371_ <= 256u) {
                                                            phi_7267_ = (_e371_ - 1u);
                                                        } else {
                                                            phi_7267_ = 255u;
                                                        }
                                                        let _e2834_ = phi_7267_;
                                                        phi_7268_ = _e2834_;
                                                    }
                                                    let _e2836_ = phi_7268_;
                                                    if _e1840_ {
                                                    } else {
                                                        phi_9951_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e131_] = _e2820_;
                                                    if _e1843_ {
                                                    } else {
                                                        phi_9951_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e1842_] = _e2830_;
                                                    if _e1845_ {
                                                        let _e2837_ = bitcast<u32>(_e2483_);
                                                        let _e2838_ = (_e2837_ & 2139095040u);
                                                        let _e2839_ = (_e2838_ == 2139095040u);
                                                        if _e2839_ {
                                                            if ((_e2837_ & 2147483647u) > 2139095040u) {
                                                                phi_7352_ = 0f;
                                                            } else {
                                                                if ((_e2837_ & 2147483648u) == 0u) {
                                                                    phi_7351_ = 1000000f;
                                                                } else {
                                                                    phi_7351_ = -1000000f;
                                                                }
                                                                let _e2856_ = phi_7351_;
                                                                phi_7352_ = _e2856_;
                                                            }
                                                            let _e2858_ = phi_7352_;
                                                            phi_7411_ = _e2858_;
                                                        } else {
                                                            if (_e2483_ < -1000000f) {
                                                                phi_7410_ = -1000000f;
                                                            } else {
                                                                if (_e2483_ > 1000000f) {
                                                                    phi_7409_ = 1000000f;
                                                                } else {
                                                                    if _e2839_ {
                                                                        phi_7403_ = true;
                                                                    } else {
                                                                        phi_7403_ = (_e2838_ == 0u);
                                                                    }
                                                                    let _e2844_ = phi_7403_;
                                                                    phi_7409_ = bitcast<f32>(select(_e2837_, 0u, _e2844_));
                                                                }
                                                                let _e2848_ = phi_7409_;
                                                                phi_7410_ = _e2848_;
                                                            }
                                                            let _e2850_ = phi_7410_;
                                                            phi_7411_ = _e2850_;
                                                        }
                                                        let _e2860_ = phi_7411_;
                                                        halo[0] = _e2860_;
                                                        let _e2866_ = select(0f, _e2476_, (bitcast<f32>((bitcast<u32>(_e2476_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e2868_ = select(_e2866_, -4096f, (_e2866_ < -4096f));
                                                        halo[1] = select(_e2868_, 4096f, (_e2868_ > 4096f));
                                                    }
                                                    workgroupBarrier();
                                                    if _e1845_ {
                                                        let _e2878_ = halo[0];
                                                        phi_7453_ = _e2878_;
                                                    } else {
                                                        let _e2873_ = ((_e131_ - 1u) & 255u);
                                                        if (_e2873_ < 512u) {
                                                        } else {
                                                            phi_9951_ = true;
                                                            break;
                                                        }
                                                        let _e2876_ = scan_scratch[_e2873_];
                                                        phi_7453_ = _e2876_;
                                                    }
                                                    let _e2880_ = phi_7453_;
                                                    if _e1845_ {
                                                        let _e2888_ = halo[1];
                                                        phi_7470_ = _e2888_;
                                                    } else {
                                                        let _e2883_ = (256u + ((_e131_ - 1u) & 255u));
                                                        if (_e2883_ < 512u) {
                                                        } else {
                                                            phi_9951_ = true;
                                                            break;
                                                        }
                                                        let _e2886_ = scan_scratch[_e2883_];
                                                        phi_7470_ = _e2886_;
                                                    }
                                                    let _e2890_ = phi_7470_;
                                                    if _e1551_ {
                                                        if (_e2836_ < 512u) {
                                                        } else {
                                                            phi_9951_ = true;
                                                            break;
                                                        }
                                                        let _e2895_ = scan_scratch[_e2836_];
                                                        phi_7484_ = _e2895_;
                                                    } else {
                                                        let _e2892_ = halo[0];
                                                        phi_7484_ = _e2892_;
                                                    }
                                                    let _e2897_ = phi_7484_;
                                                    if _e1551_ {
                                                        let _e2900_ = (256u + _e2836_);
                                                        if (_e2900_ < 512u) {
                                                        } else {
                                                            phi_9951_ = true;
                                                            break;
                                                        }
                                                        let _e2903_ = scan_scratch[_e2900_];
                                                        phi_7499_ = _e2903_;
                                                    } else {
                                                        let _e2899_ = halo[1];
                                                        phi_7499_ = _e2899_;
                                                    }
                                                    let _e2905_ = phi_7499_;
                                                    workgroupBarrier();
                                                    if _e365_ {
                                                        let _e2910_ = select(0f, _e2890_, (bitcast<f32>((bitcast<u32>(_e2890_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e2912_ = select(_e2910_, -4096f, (_e2910_ < -4096f));
                                                        let _e2914_ = select(_e2912_, 4096f, (_e2912_ > 4096f));
                                                        let _e2919_ = select(0f, _e2830_, (bitcast<f32>((bitcast<u32>(_e2830_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e2921_ = select(_e2919_, -4096f, (_e2919_ < -4096f));
                                                        let _e2923_ = select(_e2921_, 4096f, (_e2921_ > 4096f));
                                                        let _e2924_ = (_e2923_ * _e2923_);
                                                        let _e2925_ = (_e2914_ * _e2914_);
                                                        let _e2926_ = (1f + _e2924_);
                                                        let _e2927_ = (1f + _e2925_);
                                                        if (_e2926_ != _e2926_) {
                                                            phi_9098_ = true;
                                                        } else {
                                                            phi_9098_ = (0.000000000001f >= _e2926_);
                                                        }
                                                        let _e2931_ = phi_9098_;
                                                        let _e2932_ = select(_e2926_, 0.000000000001f, _e2931_);
                                                        let _e2933_ = (0.5f * _e2932_);
                                                        let _e2938_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2932_) >> bitcast<u32>(1i))));
                                                        let _e2942_ = (_e2938_ * (1.5f - (_e2933_ * (_e2938_ * _e2938_))));
                                                        let _e2946_ = (_e2942_ * (1.5f - (_e2933_ * (_e2942_ * _e2942_))));
                                                        let _e2950_ = (_e2946_ * (1.5f - (_e2933_ * (_e2946_ * _e2946_))));
                                                        if (_e2927_ != _e2927_) {
                                                            phi_9113_ = true;
                                                        } else {
                                                            phi_9113_ = (0.000000000001f >= _e2927_);
                                                        }
                                                        let _e2954_ = phi_9113_;
                                                        let _e2955_ = select(_e2927_, 0.000000000001f, _e2954_);
                                                        let _e2956_ = (0.5f * _e2955_);
                                                        let _e2961_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2955_) >> bitcast<u32>(1i))));
                                                        let _e2965_ = (_e2961_ * (1.5f - (_e2956_ * (_e2961_ * _e2961_))));
                                                        let _e2969_ = (_e2965_ * (1.5f - (_e2956_ * (_e2965_ * _e2965_))));
                                                        let _e2973_ = (_e2969_ * (1.5f - (_e2956_ * (_e2969_ * _e2969_))));
                                                        let _e2974_ = (_e2926_ * _e2950_);
                                                        let _e2975_ = (_e2927_ * _e2973_);
                                                        let _e2976_ = (_e2974_ + 1f);
                                                        let _e2979_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2976_)));
                                                        let _e2983_ = (_e2979_ + (_e2979_ * (1f - (_e2976_ * _e2979_))));
                                                        let _e2987_ = (_e2983_ + (_e2983_ * (1f - (_e2976_ * _e2983_))));
                                                        let _e2992_ = (_e2924_ * (_e2987_ + (_e2987_ * (1f - (_e2976_ * _e2987_)))));
                                                        let _e2993_ = (_e2975_ + 1f);
                                                        let _e2996_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2993_)));
                                                        let _e3000_ = (_e2996_ + (_e2996_ * (1f - (_e2993_ * _e2996_))));
                                                        let _e3004_ = (_e3000_ + (_e3000_ * (1f - (_e2993_ * _e3000_))));
                                                        let _e3009_ = (_e2925_ * (_e3004_ + (_e3004_ * (1f - (_e2993_ * _e3004_)))));
                                                        let _e3010_ = (_e2974_ + _e2975_);
                                                        let _e3013_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3010_)));
                                                        let _e3017_ = (_e3013_ + (_e3013_ * (1f - (_e3010_ * _e3013_))));
                                                        let _e3021_ = (_e3017_ + (_e3017_ * (1f - (_e3010_ * _e3017_))));
                                                        let _e3025_ = (_e3021_ + (_e3021_ * (1f - (_e3010_ * _e3021_))));
                                                        let _e3031_ = (((_e2923_ + _e2914_) * _e3025_) * (1f + (0.5f * (_e2950_ * _e2973_))));
                                                        let _e3032_ = (_e2992_ + _e3009_);
                                                        let _e3043_ = ((((((_e3032_ * (2f + _e3032_)) + ((_e2992_ * _e3009_) * (1f + _e3032_))) + (_e2923_ * _e2914_)) * _e3025_) * _e2950_) * _e2973_);
                                                        let _e3046_ = bitcast<f32>((bitcast<u32>(_e2914_) & 2147483647u));
                                                        let _e3049_ = bitcast<f32>((bitcast<u32>(_e2923_) & 2147483647u));
                                                        let _e3050_ = (_e3046_ != _e3046_);
                                                        if _e3050_ {
                                                            phi_9128_ = true;
                                                        } else {
                                                            phi_9128_ = (_e3049_ >= _e3046_);
                                                        }
                                                        let _e3053_ = phi_9128_;
                                                        if (select(_e3046_, _e3049_, _e3053_) <= 0f) {
                                                            phi_7705_ = 0f;
                                                            phi_7706_ = 0f;
                                                        } else {
                                                            let _e3057_ = select(_e3031_, -1f, (_e3031_ < -1f));
                                                            let _e3061_ = select(_e3043_, 0f, (_e3043_ < 0f));
                                                            phi_7705_ = select(_e3061_, 1f, (_e3061_ > 1f));
                                                            phi_7706_ = select(_e3057_, 1f, (_e3057_ > 1f));
                                                        }
                                                        let _e3065_ = phi_7705_;
                                                        let _e3067_ = phi_7706_;
                                                        if (_e1224_ > 0f) {
                                                            if _e3050_ {
                                                                phi_9143_ = true;
                                                            } else {
                                                                phi_9143_ = (_e3049_ >= _e3046_);
                                                            }
                                                            let _e3071_ = phi_9143_;
                                                            let _e3072_ = select(_e3046_, _e3049_, _e3071_);
                                                            if (_e3072_ <= 0f) {
                                                                phi_7939_ = type_21_(0f, 0f, 0f);
                                                                phi_7940_ = type_21_();
                                                                phi_7941_ = true;
                                                            } else {
                                                                let _e3074_ = (_e2914_ != _e2914_);
                                                                if _e3074_ {
                                                                    phi_9158_ = true;
                                                                } else {
                                                                    phi_9158_ = (_e2923_ <= _e2914_);
                                                                }
                                                                let _e3077_ = phi_9158_;
                                                                let _e3078_ = select(_e2914_, _e2923_, _e3077_);
                                                                if _e3074_ {
                                                                    phi_9173_ = true;
                                                                } else {
                                                                    phi_9173_ = (_e2923_ >= _e2914_);
                                                                }
                                                                let _e3081_ = phi_9173_;
                                                                let _e3082_ = select(_e2914_, _e2923_, _e3081_);
                                                                let _e3084_ = select(_e3078_, -1f, (_e3078_ < -1f));
                                                                let _e3086_ = select(_e3084_, 1f, (_e3084_ > 1f));
                                                                let _e3088_ = select(_e3082_, -1f, (_e3082_ < -1f));
                                                                let _e3090_ = select(_e3088_, 1f, (_e3088_ > 1f));
                                                                let _e3091_ = (_e3090_ - _e3086_);
                                                                if (_e3091_ != _e3091_) {
                                                                    phi_9188_ = true;
                                                                } else {
                                                                    phi_9188_ = (0f >= _e3091_);
                                                                }
                                                                let _e3095_ = phi_9188_;
                                                                let _e3096_ = select(_e3091_, 0f, _e3095_);
                                                                let _e3097_ = (_e3090_ + _e3086_);
                                                                let _e3098_ = (0.5f * _e3097_);
                                                                let _e3099_ = (0.5f * _e3091_);
                                                                let _e3100_ = (_e3098_ * _e3098_);
                                                                let _e3101_ = (_e3099_ * _e3099_);
                                                                let _e3103_ = (1f - (_e3100_ + _e3101_));
                                                                let _e3107_ = ((_e3103_ * _e3103_) + ((4f * _e3100_) * _e3101_));
                                                                let _e3108_ = (_e3098_ * _e3103_);
                                                                let _e3109_ = (_e3108_ * _e3107_);
                                                                if (_e3072_ <= 1f) {
                                                                    let _e3181_ = (2f * _e3100_);
                                                                    let _e3187_ = (((_e3103_ - _e3181_) * _e3107_) + (_e3108_ * ((_e3097_ * 2f) * ((2f * _e3101_) - _e3103_))));
                                                                    let _e3195_ = (select(-1f, 1f, (_e2923_ >= _e2914_)) * (_e3098_ * (((_e3091_ * -1f) * _e3107_) + (_e3103_ * ((_e3091_ * 2f) * (_e3181_ - _e3103_))))));
                                                                    let _e3200_ = bitcast<u32>(_e3109_);
                                                                    let _e3201_ = (_e3200_ & 2139095040u);
                                                                    if (_e3201_ == 2139095040u) {
                                                                        phi_7861_ = true;
                                                                    } else {
                                                                        phi_7861_ = (_e3201_ == 0u);
                                                                    }
                                                                    let _e3205_ = phi_7861_;
                                                                    phi_7933_ = type_21_(bitcast<f32>(select(_e3200_, 0u, _e3205_)), (0.5f * (_e3187_ - _e3195_)), (0.5f * (_e3187_ + _e3195_)));
                                                                    phi_7934_ = type_21_();
                                                                    phi_7935_ = true;
                                                                } else {
                                                                    let _e3111_ = (_e3082_ - _e3078_);
                                                                    if (_e3096_ <= 0f) {
                                                                        phi_7926_ = type_21_();
                                                                        phi_7927_ = true;
                                                                    } else {
                                                                        let _e3113_ = (_e3111_ <= 0.000001f);
                                                                        if _e3113_ {
                                                                            phi_7925_ = type_21_();
                                                                        } else {
                                                                            if (_e3111_ != _e3111_) {
                                                                                phi_9203_ = true;
                                                                            } else {
                                                                                phi_9203_ = (0.000001f >= _e3111_);
                                                                            }
                                                                            let _e3117_ = phi_9203_;
                                                                            let _e3118_ = select(_e3111_, 0.000001f, _e3117_);
                                                                            let _e3121_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3118_)));
                                                                            let _e3125_ = (_e3121_ + (_e3121_ * (1f - (_e3118_ * _e3121_))));
                                                                            let _e3129_ = (_e3125_ + (_e3125_ * (1f - (_e3118_ * _e3125_))));
                                                                            let _e3133_ = (_e3129_ + (_e3129_ * (1f - (_e3118_ * _e3129_))));
                                                                            let _e3135_ = (_e3109_ * (_e3096_ * _e3133_));
                                                                            if ((_e2923_ - _e2914_) >= 0f) {
                                                                                phi_7901_ = _e3133_;
                                                                            } else {
                                                                                phi_7901_ = -(_e3133_);
                                                                            }
                                                                            let _e3140_ = phi_7901_;
                                                                            if (_e3049_ >= 1f) {
                                                                                phi_9222_ = 0f;
                                                                            } else {
                                                                                let _e3142_ = (1f - _e2924_);
                                                                                phi_9222_ = (((_e2923_ * _e3142_) * _e3142_) * _e3142_);
                                                                            }
                                                                            let _e3147_ = phi_9222_;
                                                                            if (_e3046_ >= 1f) {
                                                                                phi_9237_ = 0f;
                                                                            } else {
                                                                                let _e3151_ = (1f - _e2925_);
                                                                                phi_9237_ = (((_e2914_ * _e3151_) * _e3151_) * _e3151_);
                                                                            }
                                                                            let _e3156_ = phi_9237_;
                                                                            let _e3159_ = bitcast<u32>(_e3135_);
                                                                            let _e3160_ = (_e3159_ & 2139095040u);
                                                                            if (_e3160_ == 2139095040u) {
                                                                                phi_7918_ = true;
                                                                            } else {
                                                                                phi_7918_ = (_e3160_ == 0u);
                                                                            }
                                                                            let _e3164_ = phi_7918_;
                                                                            phi_7925_ = type_21_(bitcast<f32>(select(_e3159_, 0u, _e3164_)), ((_e3135_ - _e3156_) * _e3140_), ((_e3147_ - _e3135_) * _e3140_));
                                                                        }
                                                                        let _e3169_ = phi_7925_;
                                                                        phi_7926_ = _e3169_;
                                                                        phi_7927_ = _e3113_;
                                                                    }
                                                                    let _e3171_ = phi_7926_;
                                                                    let _e3173_ = phi_7927_;
                                                                    if _e3173_ {
                                                                        phi_7932_ = type_21_(0f, 0f, 0f);
                                                                    } else {
                                                                        phi_7932_ = type_21_();
                                                                    }
                                                                    let _e3175_ = phi_7932_;
                                                                    phi_7933_ = _e3175_;
                                                                    phi_7934_ = _e3171_;
                                                                    phi_7935_ = _e3173_;
                                                                }
                                                                let _e3210_ = phi_7933_;
                                                                let _e3212_ = phi_7934_;
                                                                let _e3214_ = phi_7935_;
                                                                phi_7939_ = _e3210_;
                                                                phi_7940_ = _e3212_;
                                                                phi_7941_ = _e3214_;
                                                            }
                                                            let _e3216_ = phi_7939_;
                                                            let _e3218_ = phi_7940_;
                                                            let _e3220_ = phi_7941_;
                                                            if _e3220_ {
                                                                phi_7945_ = _e3216_;
                                                            } else {
                                                                phi_7945_ = _e3218_;
                                                            }
                                                            let _e3222_ = phi_7945_;
                                                            phi_7951_ = (((1f - _e1224_) * _e3067_) + (_e1224_ * _e3222_.member));
                                                        } else {
                                                            phi_7951_ = _e3067_;
                                                        }
                                                        let _e3229_ = phi_7951_;
                                                        let _e3232_ = bitcast<u32>((_e3229_ + (_e1193_ * _e3065_)));
                                                        let _e3233_ = (_e3232_ & 2139095040u);
                                                        if (_e3233_ == 2139095040u) {
                                                            phi_7964_ = true;
                                                        } else {
                                                            phi_7964_ = (_e3233_ == 0u);
                                                        }
                                                        let _e3237_ = phi_7964_;
                                                        phi_7970_ = bitcast<f32>(select(_e3232_, 0u, _e3237_));
                                                    } else {
                                                        phi_7970_ = 0f;
                                                    }
                                                    let _e3241_ = phi_7970_;
                                                    if _e158_ {
                                                        if _e1840_ {
                                                        } else {
                                                            phi_9951_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e131_] = _e3241_;
                                                        if _e1845_ {
                                                            let _e3259_ = bitcast<u32>(_e2490_);
                                                            let _e3260_ = (_e3259_ & 2139095040u);
                                                            if (_e3260_ == 2139095040u) {
                                                                phi_7994_ = true;
                                                            } else {
                                                                phi_7994_ = (_e3260_ == 0u);
                                                            }
                                                            let _e3264_ = phi_7994_;
                                                            halo[2] = bitcast<f32>(select(_e3259_, 0u, _e3264_));
                                                        }
                                                        workgroupBarrier();
                                                        if _e1845_ {
                                                            let _e3274_ = halo[2];
                                                            phi_8016_ = _e3274_;
                                                        } else {
                                                            let _e3269_ = ((_e131_ - 1u) & 255u);
                                                            if (_e3269_ < 512u) {
                                                            } else {
                                                                phi_9951_ = true;
                                                                break;
                                                            }
                                                            let _e3272_ = scan_scratch[_e3269_];
                                                            phi_8016_ = _e3272_;
                                                        }
                                                        let _e3276_ = phi_8016_;
                                                        if _e1551_ {
                                                            if (_e2836_ < 512u) {
                                                            } else {
                                                                phi_9951_ = true;
                                                                break;
                                                            }
                                                            let _e3281_ = scan_scratch[_e2836_];
                                                            phi_8030_ = _e3281_;
                                                        } else {
                                                            let _e3278_ = halo[2];
                                                            phi_8030_ = _e3278_;
                                                        }
                                                        let _e3283_ = phi_8030_;
                                                        workgroupBarrier();
                                                        if _e365_ {
                                                            let _e3290_ = bitcast<u32>((((1f - _e1255_) * (0.5f * (_e3241_ + _e3276_))) + (_e1255_ * _e2880_)));
                                                            let _e3291_ = (_e3290_ & 2139095040u);
                                                            if (_e3291_ == 2139095040u) {
                                                                phi_8050_ = true;
                                                            } else {
                                                                phi_8050_ = (_e3291_ == 0u);
                                                            }
                                                            let _e3295_ = phi_8050_;
                                                            phi_8056_ = bitcast<f32>(select(_e3290_, 0u, _e3295_));
                                                        } else {
                                                            phi_8056_ = 0f;
                                                        }
                                                        let _e3299_ = phi_8056_;
                                                        phi_8085_ = type_22_(_e3299_, _e2596_, _e2620_, _e2905_, _e2897_, _e3283_);
                                                    } else {
                                                        if _e365_ {
                                                            let _e3248_ = bitcast<u32>((((1f - _e1255_) * _e3241_) + (_e1255_ * (0.5f * (_e2820_ + _e2880_)))));
                                                            let _e3249_ = (_e3248_ & 2139095040u);
                                                            if (_e3249_ == 2139095040u) {
                                                                phi_8077_ = true;
                                                            } else {
                                                                phi_8077_ = (_e3249_ == 0u);
                                                            }
                                                            let _e3253_ = phi_8077_;
                                                            phi_8083_ = bitcast<f32>(select(_e3248_, 0u, _e3253_));
                                                        } else {
                                                            phi_8083_ = 0f;
                                                        }
                                                        let _e3257_ = phi_8083_;
                                                        phi_8085_ = type_22_(_e3257_, _e2596_, _e2620_, _e2905_, _e2897_, 0f);
                                                    }
                                                    let _e3302_ = phi_8085_;
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_8102_ = vec4<f32>(_e3302_.member, _e768_.y, _e768_.z, _e768_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8102_ = vec4<f32>(_e768_.x, _e3302_.member, _e768_.z, _e768_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8102_ = vec4<f32>(_e768_.x, _e768_.y, _e3302_.member, _e768_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8102_ = vec4<f32>(_e768_.x, _e768_.y, _e768_.z, _e3302_.member);
                                                            break;
                                                        }
                                                    }
                                                    let _e3331_ = phi_8102_;
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_8113_ = vec4<f32>(_e3302_.member_1_, _e764_.y, _e764_.z, _e764_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8113_ = vec4<f32>(_e764_.x, _e3302_.member_1_, _e764_.z, _e764_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8113_ = vec4<f32>(_e764_.x, _e764_.y, _e3302_.member_1_, _e764_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8113_ = vec4<f32>(_e764_.x, _e764_.y, _e764_.z, _e3302_.member_1_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3354_ = phi_8113_;
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_8124_ = vec4<f32>(_e3302_.member_2_, _e784_.y, _e784_.z, _e784_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8124_ = vec4<f32>(_e784_.x, _e3302_.member_2_, _e784_.z, _e784_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8124_ = vec4<f32>(_e784_.x, _e784_.y, _e3302_.member_2_, _e784_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8124_ = vec4<f32>(_e784_.x, _e784_.y, _e784_.z, _e3302_.member_2_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3377_ = phi_8124_;
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_8135_ = vec4<f32>(_e3302_.member_3_, _e780_.y, _e780_.z, _e780_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8135_ = vec4<f32>(_e780_.x, _e3302_.member_3_, _e780_.z, _e780_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8135_ = vec4<f32>(_e780_.x, _e780_.y, _e3302_.member_3_, _e780_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8135_ = vec4<f32>(_e780_.x, _e780_.y, _e780_.z, _e3302_.member_3_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3400_ = phi_8135_;
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_8146_ = vec4<f32>(_e3302_.member_4_, _e776_.y, _e776_.z, _e776_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8146_ = vec4<f32>(_e776_.x, _e3302_.member_4_, _e776_.z, _e776_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8146_ = vec4<f32>(_e776_.x, _e776_.y, _e3302_.member_4_, _e776_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8146_ = vec4<f32>(_e776_.x, _e776_.y, _e776_.z, _e3302_.member_4_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3423_ = phi_8146_;
                                                    switch bitcast<i32>(_e790_) {
                                                        case 0: {
                                                            phi_8157_ = vec4<f32>(_e3302_.member_5_, _e772_.y, _e772_.z, _e772_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8157_ = vec4<f32>(_e772_.x, _e3302_.member_5_, _e772_.z, _e772_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8157_ = vec4<f32>(_e772_.x, _e772_.y, _e3302_.member_5_, _e772_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8157_ = vec4<f32>(_e772_.x, _e772_.y, _e772_.z, _e3302_.member_5_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3446_ = phi_8157_;
                                                    phi_9953_ = _e2533_;
                                                    phi_8158_ = _e3354_;
                                                    phi_8159_ = _e3331_;
                                                    phi_8160_ = _e3446_;
                                                    phi_8161_ = _e3423_;
                                                    phi_8162_ = _e3400_;
                                                    phi_8163_ = _e3377_;
                                                }
                                                let _e3448_ = phi_9953_;
                                                let _e3450_ = phi_8158_;
                                                let _e3452_ = phi_8159_;
                                                let _e3454_ = phi_8160_;
                                                let _e3456_ = phi_8161_;
                                                let _e3458_ = phi_8162_;
                                                let _e3460_ = phi_8163_;
                                                phi_9952_ = _e3448_;
                                                phi_1353_ = _e3450_;
                                                phi_1356_ = _e2363_;
                                                phi_1358_ = _e3452_;
                                                phi_1360_ = _e2340_;
                                                phi_1362_ = _e3454_;
                                                phi_1364_ = _e2455_;
                                                phi_1366_ = _e3456_;
                                                phi_1368_ = _e2432_;
                                                phi_1370_ = _e3458_;
                                                phi_1372_ = _e2409_;
                                                phi_1374_ = _e3460_;
                                                phi_1376_ = _e2386_;
                                                phi_1378_ = (_e788_ + 1u);
                                            } else {
                                                phi_9952_ = _e762_;
                                                phi_1353_ = vec4<f32>();
                                                phi_1356_ = vec4<f32>();
                                                phi_1358_ = vec4<f32>();
                                                phi_1360_ = vec4<f32>();
                                                phi_1362_ = vec4<f32>();
                                                phi_1364_ = vec4<f32>();
                                                phi_1366_ = vec4<f32>();
                                                phi_1368_ = vec4<f32>();
                                                phi_1370_ = vec4<f32>();
                                                phi_1372_ = vec4<f32>();
                                                phi_1374_ = vec4<f32>();
                                                phi_1376_ = vec4<f32>();
                                                phi_1378_ = u32();
                                            }
                                            let _e3463_ = phi_9952_;
                                            let _e3465_ = phi_1353_;
                                            let _e3467_ = phi_1356_;
                                            let _e3469_ = phi_1358_;
                                            let _e3471_ = phi_1360_;
                                            let _e3473_ = phi_1362_;
                                            let _e3475_ = phi_1364_;
                                            let _e3477_ = phi_1366_;
                                            let _e3479_ = phi_1368_;
                                            let _e3481_ = phi_1370_;
                                            let _e3483_ = phi_1372_;
                                            let _e3485_ = phi_1374_;
                                            let _e3487_ = phi_1376_;
                                            let _e3489_ = phi_1378_;
                                            phi_9345_ = _e3463_;
                                            phi_1352_ = _e3465_;
                                            phi_1355_ = _e3467_;
                                            phi_1357_ = _e3469_;
                                            phi_1359_ = _e3471_;
                                            phi_1361_ = _e3473_;
                                            phi_1363_ = _e3475_;
                                            phi_1365_ = _e3477_;
                                            phi_1367_ = _e3479_;
                                            phi_1369_ = _e3481_;
                                            phi_1371_ = _e3483_;
                                            phi_1373_ = _e3485_;
                                            phi_1375_ = _e3487_;
                                            phi_1377_ = _e3489_;
                                            phi_9951_ = _e3463_;
                                            if !(_e789_) {
                                                break;
                                            }
                                        }
                                        let _e3492_ = phi_9951_;
                                        phi_10192_ = _e3492_;
                                        if _e3492_ {
                                            break;
                                        }
                                        if _e365_ {
                                            let _e3493_ = (_e705_ < _e127_);
                                            if _e3493_ {
                                                if _e3493_ {
                                                } else {
                                                    phi_10192_ = true;
                                                    break;
                                                }
                                                let _e3497_ = local_4_;
                                                y_s_outputs.member[_e705_] = _e3497_;
                                            }
                                            let _e3498_ = (_e705_ < _e129_);
                                            if _e3498_ {
                                                if _e3498_ {
                                                } else {
                                                    phi_10192_ = true;
                                                    break;
                                                }
                                                let _e3502_ = local_5_;
                                                e_outputs.member[_e705_] = _e3502_;
                                            }
                                            if _e156_ {
                                            } else {
                                                let _e3503_ = (_e705_ + 1u);
                                                let _e3504_ = (_e3503_ < _e127_);
                                                if _e3504_ {
                                                    if _e3504_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    let _e3508_ = local_6_;
                                                    y_s_outputs.member[_e3503_] = _e3508_;
                                                }
                                                let _e3509_ = (_e3503_ < _e129_);
                                                if _e3509_ {
                                                    if _e3509_ {
                                                    } else {
                                                        phi_10192_ = true;
                                                        break;
                                                    }
                                                    let _e3513_ = local_7_;
                                                    e_outputs.member[_e3503_] = _e3513_;
                                                }
                                            }
                                        }
                                        phi_10193_ = _e3492_;
                                        let _e4429_ = local_40_;
                                        phi_562_ = _e4429_;
                                        let _e4432_ = local_41_;
                                        phi_565_ = _e4432_;
                                        let _e4435_ = local_42_;
                                        phi_567_ = _e4435_;
                                        let _e4438_ = local_43_;
                                        phi_569_ = _e4438_;
                                        let _e4441_ = local_44_;
                                        phi_571_ = _e4441_;
                                        let _e4444_ = local_45_;
                                        phi_573_ = _e4444_;
                                        let _e4447_ = local_46_;
                                        phi_575_ = _e4447_;
                                        let _e4450_ = local_47_;
                                        phi_577_ = _e4450_;
                                        phi_579_ = (_e361_ + 1u);
                                    } else {
                                        phi_10193_ = _e343_;
                                        phi_562_ = vec4<f32>();
                                        phi_565_ = vec4<f32>();
                                        phi_567_ = vec4<f32>();
                                        phi_569_ = vec4<f32>();
                                        phi_571_ = vec4<f32>();
                                        phi_573_ = vec4<f32>();
                                        phi_575_ = vec4<f32>();
                                        phi_577_ = vec4<f32>();
                                        phi_579_ = u32();
                                    }
                                    let _e3516_ = phi_10193_;
                                    let _e3518_ = phi_562_;
                                    let _e3520_ = phi_565_;
                                    let _e3522_ = phi_567_;
                                    let _e3524_ = phi_569_;
                                    let _e3526_ = phi_571_;
                                    let _e3528_ = phi_573_;
                                    let _e3530_ = phi_575_;
                                    let _e3532_ = phi_577_;
                                    let _e3534_ = phi_579_;
                                    phi_9434_ = _e3516_;
                                    phi_561_ = _e3518_;
                                    phi_564_ = _e3520_;
                                    phi_566_ = _e3522_;
                                    phi_568_ = _e3524_;
                                    phi_570_ = _e3526_;
                                    phi_572_ = _e3528_;
                                    phi_574_ = _e3530_;
                                    phi_576_ = _e3532_;
                                    phi_578_ = _e3534_;
                                    phi_10192_ = _e3516_;
                                    if !(_e362_) {
                                        break;
                                    }
                                }
                                let _e3537_ = phi_10192_;
                                if _e3537_ {
                                    break;
                                }
                                if (_e131_ == 0u) {
                                    let _e3540_ = (_e269_ + (_e284_ * 8u));
                                    let _e3542_ = local_8_;
                                    let _e3544_ = bitcast<u32>(_e3542_.x);
                                    let _e3545_ = (_e3544_ & 2139095040u);
                                    if (_e3545_ == 2139095040u) {
                                        phi_8231_ = true;
                                    } else {
                                        phi_8231_ = (_e3545_ == 0u);
                                    }
                                    let _e3549_ = phi_8231_;
                                    let _e3553_ = local_9_;
                                    let _e3555_ = bitcast<u32>(_e3553_.y);
                                    let _e3556_ = (_e3555_ & 2139095040u);
                                    if (_e3556_ == 2139095040u) {
                                        phi_8248_ = true;
                                    } else {
                                        phi_8248_ = (_e3556_ == 0u);
                                    }
                                    let _e3560_ = phi_8248_;
                                    let _e3564_ = local_10_;
                                    let _e3566_ = bitcast<u32>(_e3564_.z);
                                    let _e3567_ = (_e3566_ & 2139095040u);
                                    if (_e3567_ == 2139095040u) {
                                        phi_8265_ = true;
                                    } else {
                                        phi_8265_ = (_e3567_ == 0u);
                                    }
                                    let _e3571_ = phi_8265_;
                                    let _e3575_ = local_11_;
                                    let _e3577_ = bitcast<u32>(_e3575_.w);
                                    let _e3578_ = (_e3577_ & 2139095040u);
                                    if (_e3578_ == 2139095040u) {
                                        phi_8282_ = true;
                                    } else {
                                        phi_8282_ = (_e3578_ == 0u);
                                    }
                                    let _e3582_ = phi_8282_;
                                    let _e3586_ = (_e3540_ < _e125_);
                                    if _e3586_ {
                                        if _e3586_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3540_] = vec4<f32>(bitcast<f32>(select(_e3544_, 0u, _e3549_)), bitcast<f32>(select(_e3555_, 0u, _e3560_)), bitcast<f32>(select(_e3566_, 0u, _e3571_)), bitcast<f32>(select(_e3577_, 0u, _e3582_)));
                                    }
                                    let _e3589_ = (_e3540_ + 1u);
                                    let _e3591_ = local_12_;
                                    let _e3593_ = bitcast<u32>(_e3591_.x);
                                    let _e3594_ = (_e3593_ & 2139095040u);
                                    if (_e3594_ == 2139095040u) {
                                        phi_8311_ = true;
                                    } else {
                                        phi_8311_ = (_e3594_ == 0u);
                                    }
                                    let _e3598_ = phi_8311_;
                                    let _e3602_ = local_13_;
                                    let _e3604_ = bitcast<u32>(_e3602_.y);
                                    let _e3605_ = (_e3604_ & 2139095040u);
                                    if (_e3605_ == 2139095040u) {
                                        phi_8328_ = true;
                                    } else {
                                        phi_8328_ = (_e3605_ == 0u);
                                    }
                                    let _e3609_ = phi_8328_;
                                    let _e3613_ = local_14_;
                                    let _e3615_ = bitcast<u32>(_e3613_.z);
                                    let _e3616_ = (_e3615_ & 2139095040u);
                                    if (_e3616_ == 2139095040u) {
                                        phi_8345_ = true;
                                    } else {
                                        phi_8345_ = (_e3616_ == 0u);
                                    }
                                    let _e3620_ = phi_8345_;
                                    let _e3624_ = local_15_;
                                    let _e3626_ = bitcast<u32>(_e3624_.w);
                                    let _e3627_ = (_e3626_ & 2139095040u);
                                    if (_e3627_ == 2139095040u) {
                                        phi_8362_ = true;
                                    } else {
                                        phi_8362_ = (_e3627_ == 0u);
                                    }
                                    let _e3631_ = phi_8362_;
                                    let _e3635_ = (_e3589_ < _e125_);
                                    if _e3635_ {
                                        if _e3635_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3589_] = vec4<f32>(bitcast<f32>(select(_e3593_, 0u, _e3598_)), bitcast<f32>(select(_e3604_, 0u, _e3609_)), bitcast<f32>(select(_e3615_, 0u, _e3620_)), bitcast<f32>(select(_e3626_, 0u, _e3631_)));
                                    }
                                    let _e3638_ = (_e3540_ + 2u);
                                    let _e3640_ = local_16_;
                                    let _e3642_ = bitcast<u32>(_e3640_.x);
                                    let _e3643_ = (_e3642_ & 2139095040u);
                                    if (_e3643_ == 2139095040u) {
                                        phi_8391_ = true;
                                    } else {
                                        phi_8391_ = (_e3643_ == 0u);
                                    }
                                    let _e3647_ = phi_8391_;
                                    let _e3651_ = local_17_;
                                    let _e3653_ = bitcast<u32>(_e3651_.y);
                                    let _e3654_ = (_e3653_ & 2139095040u);
                                    if (_e3654_ == 2139095040u) {
                                        phi_8408_ = true;
                                    } else {
                                        phi_8408_ = (_e3654_ == 0u);
                                    }
                                    let _e3658_ = phi_8408_;
                                    let _e3662_ = local_18_;
                                    let _e3664_ = bitcast<u32>(_e3662_.z);
                                    let _e3665_ = (_e3664_ & 2139095040u);
                                    if (_e3665_ == 2139095040u) {
                                        phi_8425_ = true;
                                    } else {
                                        phi_8425_ = (_e3665_ == 0u);
                                    }
                                    let _e3669_ = phi_8425_;
                                    let _e3673_ = local_19_;
                                    let _e3675_ = bitcast<u32>(_e3673_.w);
                                    let _e3676_ = (_e3675_ & 2139095040u);
                                    if (_e3676_ == 2139095040u) {
                                        phi_8442_ = true;
                                    } else {
                                        phi_8442_ = (_e3676_ == 0u);
                                    }
                                    let _e3680_ = phi_8442_;
                                    let _e3684_ = (_e3638_ < _e125_);
                                    if _e3684_ {
                                        if _e3684_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3638_] = vec4<f32>(bitcast<f32>(select(_e3642_, 0u, _e3647_)), bitcast<f32>(select(_e3653_, 0u, _e3658_)), bitcast<f32>(select(_e3664_, 0u, _e3669_)), bitcast<f32>(select(_e3675_, 0u, _e3680_)));
                                    }
                                    let _e3687_ = (_e3540_ + 3u);
                                    let _e3689_ = local_20_;
                                    let _e3691_ = bitcast<u32>(_e3689_.x);
                                    let _e3692_ = (_e3691_ & 2139095040u);
                                    if (_e3692_ == 2139095040u) {
                                        phi_8471_ = true;
                                    } else {
                                        phi_8471_ = (_e3692_ == 0u);
                                    }
                                    let _e3696_ = phi_8471_;
                                    let _e3700_ = local_21_;
                                    let _e3702_ = bitcast<u32>(_e3700_.y);
                                    let _e3703_ = (_e3702_ & 2139095040u);
                                    if (_e3703_ == 2139095040u) {
                                        phi_8488_ = true;
                                    } else {
                                        phi_8488_ = (_e3703_ == 0u);
                                    }
                                    let _e3707_ = phi_8488_;
                                    let _e3711_ = local_22_;
                                    let _e3713_ = bitcast<u32>(_e3711_.z);
                                    let _e3714_ = (_e3713_ & 2139095040u);
                                    if (_e3714_ == 2139095040u) {
                                        phi_8505_ = true;
                                    } else {
                                        phi_8505_ = (_e3714_ == 0u);
                                    }
                                    let _e3718_ = phi_8505_;
                                    let _e3722_ = local_23_;
                                    let _e3724_ = bitcast<u32>(_e3722_.w);
                                    let _e3725_ = (_e3724_ & 2139095040u);
                                    if (_e3725_ == 2139095040u) {
                                        phi_8522_ = true;
                                    } else {
                                        phi_8522_ = (_e3725_ == 0u);
                                    }
                                    let _e3729_ = phi_8522_;
                                    let _e3733_ = (_e3687_ < _e125_);
                                    if _e3733_ {
                                        if _e3733_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3687_] = vec4<f32>(bitcast<f32>(select(_e3691_, 0u, _e3696_)), bitcast<f32>(select(_e3702_, 0u, _e3707_)), bitcast<f32>(select(_e3713_, 0u, _e3718_)), bitcast<f32>(select(_e3724_, 0u, _e3729_)));
                                    }
                                    let _e3736_ = (_e3540_ + 4u);
                                    let _e3738_ = local_24_;
                                    let _e3740_ = bitcast<u32>(_e3738_.x);
                                    let _e3741_ = (_e3740_ & 2139095040u);
                                    if (_e3741_ == 2139095040u) {
                                        phi_8551_ = true;
                                    } else {
                                        phi_8551_ = (_e3741_ == 0u);
                                    }
                                    let _e3745_ = phi_8551_;
                                    let _e3749_ = local_25_;
                                    let _e3751_ = bitcast<u32>(_e3749_.y);
                                    let _e3752_ = (_e3751_ & 2139095040u);
                                    if (_e3752_ == 2139095040u) {
                                        phi_8568_ = true;
                                    } else {
                                        phi_8568_ = (_e3752_ == 0u);
                                    }
                                    let _e3756_ = phi_8568_;
                                    let _e3760_ = local_26_;
                                    let _e3762_ = bitcast<u32>(_e3760_.z);
                                    let _e3763_ = (_e3762_ & 2139095040u);
                                    if (_e3763_ == 2139095040u) {
                                        phi_8585_ = true;
                                    } else {
                                        phi_8585_ = (_e3763_ == 0u);
                                    }
                                    let _e3767_ = phi_8585_;
                                    let _e3771_ = local_27_;
                                    let _e3773_ = bitcast<u32>(_e3771_.w);
                                    let _e3774_ = (_e3773_ & 2139095040u);
                                    if (_e3774_ == 2139095040u) {
                                        phi_8602_ = true;
                                    } else {
                                        phi_8602_ = (_e3774_ == 0u);
                                    }
                                    let _e3778_ = phi_8602_;
                                    let _e3782_ = (_e3736_ < _e125_);
                                    if _e3782_ {
                                        if _e3782_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3736_] = vec4<f32>(bitcast<f32>(select(_e3740_, 0u, _e3745_)), bitcast<f32>(select(_e3751_, 0u, _e3756_)), bitcast<f32>(select(_e3762_, 0u, _e3767_)), bitcast<f32>(select(_e3773_, 0u, _e3778_)));
                                    }
                                    let _e3785_ = (_e3540_ + 5u);
                                    let _e3787_ = local_28_;
                                    let _e3789_ = bitcast<u32>(_e3787_.x);
                                    let _e3790_ = (_e3789_ & 2139095040u);
                                    if (_e3790_ == 2139095040u) {
                                        phi_8631_ = true;
                                    } else {
                                        phi_8631_ = (_e3790_ == 0u);
                                    }
                                    let _e3794_ = phi_8631_;
                                    let _e3798_ = local_29_;
                                    let _e3800_ = bitcast<u32>(_e3798_.y);
                                    let _e3801_ = (_e3800_ & 2139095040u);
                                    if (_e3801_ == 2139095040u) {
                                        phi_8648_ = true;
                                    } else {
                                        phi_8648_ = (_e3801_ == 0u);
                                    }
                                    let _e3805_ = phi_8648_;
                                    let _e3809_ = local_30_;
                                    let _e3811_ = bitcast<u32>(_e3809_.z);
                                    let _e3812_ = (_e3811_ & 2139095040u);
                                    if (_e3812_ == 2139095040u) {
                                        phi_8665_ = true;
                                    } else {
                                        phi_8665_ = (_e3812_ == 0u);
                                    }
                                    let _e3816_ = phi_8665_;
                                    let _e3820_ = local_31_;
                                    let _e3822_ = bitcast<u32>(_e3820_.w);
                                    let _e3823_ = (_e3822_ & 2139095040u);
                                    if (_e3823_ == 2139095040u) {
                                        phi_8682_ = true;
                                    } else {
                                        phi_8682_ = (_e3823_ == 0u);
                                    }
                                    let _e3827_ = phi_8682_;
                                    let _e3831_ = (_e3785_ < _e125_);
                                    if _e3831_ {
                                        if _e3831_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3785_] = vec4<f32>(bitcast<f32>(select(_e3789_, 0u, _e3794_)), bitcast<f32>(select(_e3800_, 0u, _e3805_)), bitcast<f32>(select(_e3811_, 0u, _e3816_)), bitcast<f32>(select(_e3822_, 0u, _e3827_)));
                                    }
                                    let _e3834_ = (_e3540_ + 6u);
                                    let _e3836_ = local_32_;
                                    let _e3838_ = bitcast<u32>(_e3836_.x);
                                    let _e3839_ = (_e3838_ & 2139095040u);
                                    if (_e3839_ == 2139095040u) {
                                        phi_8711_ = true;
                                    } else {
                                        phi_8711_ = (_e3839_ == 0u);
                                    }
                                    let _e3843_ = phi_8711_;
                                    let _e3847_ = local_33_;
                                    let _e3849_ = bitcast<u32>(_e3847_.y);
                                    let _e3850_ = (_e3849_ & 2139095040u);
                                    if (_e3850_ == 2139095040u) {
                                        phi_8728_ = true;
                                    } else {
                                        phi_8728_ = (_e3850_ == 0u);
                                    }
                                    let _e3854_ = phi_8728_;
                                    let _e3858_ = local_34_;
                                    let _e3860_ = bitcast<u32>(_e3858_.z);
                                    let _e3861_ = (_e3860_ & 2139095040u);
                                    if (_e3861_ == 2139095040u) {
                                        phi_8745_ = true;
                                    } else {
                                        phi_8745_ = (_e3861_ == 0u);
                                    }
                                    let _e3865_ = phi_8745_;
                                    let _e3869_ = local_35_;
                                    let _e3871_ = bitcast<u32>(_e3869_.w);
                                    let _e3872_ = (_e3871_ & 2139095040u);
                                    if (_e3872_ == 2139095040u) {
                                        phi_8762_ = true;
                                    } else {
                                        phi_8762_ = (_e3872_ == 0u);
                                    }
                                    let _e3876_ = phi_8762_;
                                    let _e3880_ = (_e3834_ < _e125_);
                                    if _e3880_ {
                                        if _e3880_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3834_] = vec4<f32>(bitcast<f32>(select(_e3838_, 0u, _e3843_)), bitcast<f32>(select(_e3849_, 0u, _e3854_)), bitcast<f32>(select(_e3860_, 0u, _e3865_)), bitcast<f32>(select(_e3871_, 0u, _e3876_)));
                                    }
                                    let _e3883_ = (_e3540_ + 7u);
                                    let _e3885_ = local_36_;
                                    let _e3887_ = bitcast<u32>(_e3885_.x);
                                    let _e3888_ = (_e3887_ & 2139095040u);
                                    if (_e3888_ == 2139095040u) {
                                        phi_8791_ = true;
                                    } else {
                                        phi_8791_ = (_e3888_ == 0u);
                                    }
                                    let _e3892_ = phi_8791_;
                                    let _e3896_ = local_37_;
                                    let _e3898_ = bitcast<u32>(_e3896_.y);
                                    let _e3899_ = (_e3898_ & 2139095040u);
                                    if (_e3899_ == 2139095040u) {
                                        phi_8808_ = true;
                                    } else {
                                        phi_8808_ = (_e3899_ == 0u);
                                    }
                                    let _e3903_ = phi_8808_;
                                    let _e3907_ = local_38_;
                                    let _e3909_ = bitcast<u32>(_e3907_.z);
                                    let _e3910_ = (_e3909_ & 2139095040u);
                                    if (_e3910_ == 2139095040u) {
                                        phi_8825_ = true;
                                    } else {
                                        phi_8825_ = (_e3910_ == 0u);
                                    }
                                    let _e3914_ = phi_8825_;
                                    let _e3918_ = local_39_;
                                    let _e3920_ = bitcast<u32>(_e3918_.w);
                                    let _e3921_ = (_e3920_ & 2139095040u);
                                    if (_e3921_ == 2139095040u) {
                                        phi_8842_ = true;
                                    } else {
                                        phi_8842_ = (_e3921_ == 0u);
                                    }
                                    let _e3925_ = phi_8842_;
                                    let _e3929_ = (_e3883_ < _e125_);
                                    if _e3929_ {
                                        if _e3929_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3883_] = vec4<f32>(bitcast<f32>(select(_e3887_, 0u, _e3892_)), bitcast<f32>(select(_e3898_, 0u, _e3903_)), bitcast<f32>(select(_e3909_, 0u, _e3914_)), bitcast<f32>(select(_e3920_, 0u, _e3925_)));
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
fn strip_ds_fwd_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    function_();
    return;
}

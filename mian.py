

def cross_attention(x1, x2, filters, h=8):
    v1 = keras.layers.Conv2D(filters, (1, 1), padding='same', strides=1)(x1)
    q2 = keras.layers.Conv2D(filters, (1, 1), padding='same', strides=1)(x2)
    a1 = keras.layers.MultiHeadAttention(num_heads=h, key_dim=filters // h)(q2, v1)
    o1 = keras.layers.LayerNormalization()(a1 + v1)
    out1 = keras.layers.LayerNormalization()(o1 + keras.layers.Conv2D(filters, (1, 1), padding='same', strides=1)(o1))
    return out1

def down_block(x, filters, kernel_size=(3, 3), padding='same', strides=1):
    c = keras.layers.Conv2D(filters, kernel_size, padding=padding, strides=strides)(x)
    c = keras.layers.Activation('relu')(c)
    c = keras.layers.Conv2D(filters, kernel_size, padding=padding, strides=strides)(c)
    c = keras.layers.Activation('relu')(c)
    p = keras.layers.MaxPool2D((2, 2), (2, 2))(c)
    return p

def connect_block(x, filters, kernel_size=(3, 3)):
    c = keras.layers.Conv2D(filters, kernel_size, padding='same', strides=(1, 3))(x)
    c = keras.layers.Activation('relu')(c)
    c = keras.layers.Conv2DTranspose(filters, kernel_size, padding='valid', strides=1)(c)
    c = keras.layers.Activation('relu')(c)
    c = keras.layers.Conv2D(filters, kernel_size, padding='same', strides=1)(c)
    c = keras.layers.Activation('relu')(c)
    return c

def up_block(x, filters, kernel_size=(3, 3), padding='same', strides=1):
    us_x = keras.layers.UpSampling2D((2, 2))(x)
    c = keras.layers.Conv2D(filters, kernel_size, padding=padding, strides=strides)(us_x)
    c = keras.layers.Activation('relu')(c)
    c = keras.layers.Conv2D(filters, kernel_size, padding=padding, strides=strides)(c)
    c = keras.layers.Activation('relu')(c)
    return c

def network():
    f0 = 16
    f = [f0, f0 * 2, f0 * 4, f0 * 8, f0 * 16, f0 * 32]
    inputs1 = keras.layers.Input((data_sizeX, data_sizeY, num_channel))
    inputs2 = keras.layers.Input((data_sizeX, data_sizeY, num_channel))
    p10 = inputs1
    p11 = down_block(p10, f[0])
    p12 = down_block(p11, f[1])
    p13 = down_block(p12, f[2])
    p14 = down_block(p13, f[3])
    e1 = down_block(p14, f[4])
    p20 = inputs2
    p21 = down_block(p20, f[0])
    p22 = down_block(p21, f[1])
    p23 = down_block(p22, f[2])
    p24 = down_block(p23, f[3])
    e2 = down_block(p24, f[4])
    fu1 = cross_attention(e1, e2, f[4])
    fu2 = cross_attention(e2, e1, f[4])
    fu = connect_block(keras.layers.Concatenate()([fu1, fu2]), f[5])
    u1 = up_block(fu, f[4])
    u2 = up_block(u1, f[3])
    u3 = up_block(u2, f[2])
    u4 = up_block(u3, f[1])
    u5 = up_block(u4, f[0])
    outputs = keras.layers.Conv2D(1, (1, 1), padding='same')(u5)
    model = tf.keras.Model([inputs1, inputs2], outputs)
    return model


def get_lr_metric(optimizer):
    def learning_rate(y_true, y_pred):
        return optimizer.learning_rate
    return learning_rate

model = network()
Adam = keras.optimizers.Adam(learning_rate=1e-4)
lr_metric = get_lr_metric(Adam)
model.compile(optimizer=Adam, loss='mse', metrics=[lr_metric])